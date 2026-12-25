"""Читалка формата Kaldi nnet3 с вендорскими Q16-компонентами (модели активации Яндекса/Алисы).

Формат разобран по байтам:
  - заголовок: b'\\0B<Nnet3> ' + текстовый граф (input-node / component-node / output-node);
  - далее бинарные компоненты: '<ComponentName> name <Type> ' ... '</Type> ';
  - базовые типы Kaldi: маркер размера (0x04 = int32/float, 0x08 = double) + значение LE;
  - FV: 'FV ' + int32 n + n float32; SIM: 'SIM ' + int32 rows + int32 cols + rows*cols int16 (LE).

Запуск как скрипта печатает сводку и проверяет, что все байты до </Nnet3> прочитаны.
"""
import re
import struct
import sys

import numpy as np


class Component:
    def __init__(self, name, ctype):
        self.name = name
        self.type = ctype
        self.params = {}

    def __repr__(self):
        shapes = {}
        for k, v in self.params.items():
            if isinstance(v, np.ndarray):
                shapes[k] = tuple(v.shape)
            else:
                shapes[k] = v
        return f"Component({self.name}, {self.type}, {shapes})"


class _Cursor:
    def __init__(self, data, pos):
        self.d = data
        self.p = pos

    def word(self):
        """Читает токен до пробела включительно (пробел съедается)."""
        end = self.d.index(b" ", self.p)
        w = self.d[self.p:end].decode("ascii")
        self.p = end + 1
        return w

    def basic_int(self):
        assert self.d[self.p] == 4, f"ожидался маркер int32 @ {self.p}: {self.d[self.p]}"
        v = struct.unpack("<i", self.d[self.p + 1:self.p + 5])[0]
        self.p += 5
        return v

    def basic_float(self):
        assert self.d[self.p] == 4, f"ожидался маркер float @ {self.p}"
        v = struct.unpack("<f", self.d[self.p + 1:self.p + 5])[0]
        self.p += 5
        return v

    def basic_double(self):
        assert self.d[self.p] == 8, f"ожидался маркер double @ {self.p}"
        v = struct.unpack("<d", self.d[self.p + 1:self.p + 9])[0]
        self.p += 9
        return v

    def fv(self):
        n = self.basic_int()
        arr = np.frombuffer(self.d, dtype="<f4", count=n, offset=self.p).astype(np.float32).copy()
        self.p += 4 * n
        return arr

    def sim(self):
        rows = self.basic_int()
        cols = self.basic_int()
        n = rows * cols
        arr = np.frombuffer(self.d, dtype="<i2", count=n, offset=self.p).reshape(rows, cols).astype(np.int32).copy()
        self.p += 2 * n
        return arr


def parse_graph(text):
    """Граф: список (node_name, component_name, input_name) и имя входа/выхода."""
    nodes = []
    m_in = re.search(r"input-node name=(\S+) dim=(\d+)", text)
    input_name, input_dim = m_in.group(1), int(m_in.group(2))
    for m in re.finditer(r"component-node name=(\S+) component=(\S+) input=(\S+)", text):
        nodes.append({"node": m.group(1), "component": m.group(2), "input": m.group(3)})
    m_out = re.search(r"output-node name=(\S+) input=(\S+)", text)
    return {
        "input_name": input_name,
        "input_dim": input_dim,
        "nodes": nodes,
        "output_node": m_out.group(1),
        "output_input": m_out.group(2),
    }


def read_nnet(path):
    with open(path, "rb") as file:
        data = file.read()
    assert data.startswith(b"\x00B<Nnet3> "), "не nnet3 binary"
    i_nc = data.index(b"<NumComponents>")
    graph = parse_graph(data[:i_nc].decode("utf-8", errors="replace"))

    cur = _Cursor(data, i_nc)
    assert cur.word() == "<NumComponents>"
    n = cur.basic_int()
    comps = []
    for _ in range(n):
        assert cur.word() == "<ComponentName>"
        name = cur.word()
        tag = cur.word()
        assert tag.startswith("<") and tag.endswith(">"), tag
        ctype = tag[1:-1]
        comp = Component(name, ctype)
        while True:
            t = cur.word()
            if t == f"</{ctype}>":
                break
            key = t[1:-1] if t.startswith("<") else t
            if key == "S":
                comp.params["S"] = cur.basic_float()
            elif key == "LinearParams":
                assert cur.word() == "SIM"
                comp.params["LinearParams"] = cur.sim()
            elif key in ("BiasParams", "Bias", "Scales", "ValueAvg", "DerivAvg"):
                assert cur.word() == "FV", f"{name}/{key}: ожидался FV"
                comp.params[key] = cur.fv()
            elif key in ("ContextParam", "Dim"):
                comp.params[key] = cur.basic_int()
            elif key == "Count":
                comp.params[key] = cur.basic_double()
            else:
                raise ValueError(f"неизвестный тег {t!r} в {name} ({ctype}) @ {cur.p}")
        comps.append(comp)

    tail = cur.word()
    assert tail == "</Nnet3>", f"хвост: {tail!r}"
    rest = data[cur.p:].strip()
    assert rest == b"", f"лишние байты после </Nnet3>: {rest[:20]!r}"
    by_name = {c.name: c for c in comps}
    # Порядок вычисления — по графу (цепочка).
    ordered = []
    for nd in graph["nodes"]:
        ordered.append((nd["node"], by_name[nd["component"]]))
    return {"graph": graph, "components": comps, "ordered": ordered, "bytes": len(data)}


def summary(net):
    lines = []
    lines.append(f"input dim={net['graph']['input_dim']}  узлов графа={len(net['ordered'])}  байт={net['bytes']}")
    for node, c in net["ordered"]:
        p = c.params
        desc = []
        if "LinearParams" in p:
            desc.append(f"W{tuple(p['LinearParams'].shape)}")
        for k in ("BiasParams", "Bias", "Scales"):
            if k in p:
                desc.append(f"{k}{p[k].shape}")
        if "S" in p:
            desc.append(f"S={p['S']:.6g}")
        if "ContextParam" in p:
            desc.append(f"ctx={p['ContextParam']}")
        if "Dim" in p:
            desc.append(f"dim={p['Dim']}")
        lines.append(f"  {node:<20} {c.type:<30} {' '.join(desc)}")
    return "\n".join(lines)


def component_spans(data, components):
    cur = _Cursor(data, data.index(b"<NumComponents>"))
    assert cur.word() == "<NumComponents>" and cur.basic_int() == len(components)
    spans = {}
    for component in components:
        start = cur.p
        assert cur.word() == "<ComponentName>" and cur.word() == component.name
        assert cur.word() == f"<{component.type}>"
        payloads = {}
        for key, value in component.params.items():
            assert cur.word() == f"<{key}>"
            if key == "S":
                payloads[key] = cur.p + 1
                cur.basic_float()
            elif key == "LinearParams":
                assert cur.word() == "SIM"
                assert (cur.basic_int(), cur.basic_int()) == value.shape
                payloads[key] = cur.p
                cur.p += value.size * 2
            elif isinstance(value, np.ndarray):
                assert cur.word() == "FV" and cur.basic_int() == value.size
                payloads[key] = cur.p
                cur.p += value.size * 4
            elif key == "Count":
                cur.basic_double()
            else:
                cur.basic_int()
        assert cur.word() == f"</{component.type}>"
        spans[component.name] = (start, cur.p, payloads)
    assert cur.word() == "</Nnet3>" and not data[cur.p:].strip()
    return spans


if __name__ == "__main__":
    net = read_nnet(sys.argv[1])
    print(summary(net))
    print(f"OK: все байты прочитаны, компонентов={len(net['components'])}")
