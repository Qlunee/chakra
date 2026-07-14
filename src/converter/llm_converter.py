from ...schema.protobuf.et_def_pb2 import (
    ALL_GATHER,
    ALL_REDUCE,
    ALL_TO_ALL,
    COMM_COLL_NODE,
    COMP_NODE,
    REDUCE_SCATTER,
    GlobalMetadata,
    Node,
    AttributeProto as ChakraAttr,
)
from ..third_party.utils.protolib import encodeMessage as encode_message


class LLMConverter:
    """Converter for PD_Disaggregation LLM trace text files."""

    def __init__(self, input_filename, output_filename, num_npus, npu_offset=0, local_offloading=False):
        self.input_filename = input_filename
        self.output_filename = output_filename
        self.num_npus = num_npus
        self.npu_offset = npu_offset
        self.local_offloading = local_offloading
        self.next_node_id = 0

    def get_global_metadata(self):
        with open(self.input_filename, "r") as input_file:
            input_text = input_file.read()
        return GlobalMetadata(attr=[
            ChakraAttr(name="schema", string_val="1.0.2-chakra.0.0.4"),
            ChakraAttr(name="input_file", string_val=input_text),
            ChakraAttr(name="converter", string_val="PD_Disaggregation LLMConverter"),
        ])

    def get_node(self, name, node_type):
        node = Node()
        node.id = self.next_node_id
        self.next_node_id += 1
        node.name = name
        node.type = node_type
        node.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
        return node

    def get_comm_type(self, comm_type):
        normalized = comm_type.upper().replace("_", "")
        if normalized == "ALLREDUCE":
            return ALL_REDUCE
        if normalized == "ALLTOALL":
            return ALL_TO_ALL
        if normalized == "ALLGATHER":
            return ALL_GATHER
        if normalized == "REDUCESCATTER":
            return REDUCE_SCATTER
        return ALL_REDUCE

    def parse_layers(self):
        with open(self.input_filename, "r") as f:
            mode_line = f.readline().strip()
            mode = mode_line.split()[0].upper() if mode_line else ""
            if mode not in {"LLM", "EVENT", "PREFILL", "DECODE", "COLOCATED"}:
                raise ValueError(f"Unsupported LLM trace mode: {mode_line}")
            num_layers = int(f.readline().strip())
            f.readline()
            layers = []
            for line in f:
                if not line.strip():
                    continue
                col = line.strip().split()
                if len(col) < 10:
                    raise ValueError(f"Cannot parse LLM trace row: {line}")
                layers.append({
                    "name": col[0],
                    "comp_time": int(col[1]),
                    "comm_type": col[8],
                    "comm_size": int(col[9]),
                })
            if num_layers != len(layers):
                raise ValueError(f"Header says {num_layers} layers, parsed {len(layers)}")
            return layers

    def convert(self):
        layers = self.parse_layers()
        for npu_id in range(self.npu_offset, self.npu_offset + self.num_npus):
            self.next_node_id = 0
            output_filename = f"{self.output_filename}.{npu_id}.et"
            with open(output_filename, "wb") as g:
                encode_message(g, self.get_global_metadata())
                prev_node = None
                for layer in layers:
                    comp_node = None
                    if layer["comp_time"] > 0:
                        comp_node = self.get_node(f"COMP_NODE_{layer['name']}", COMP_NODE)
                        comp_node.duration_micros = layer["comp_time"]
                        comp_node.attr.append(ChakraAttr(name="num_ops", int64_val=layer["comp_time"]))
                        if prev_node is not None:
                            comp_node.data_deps.append(prev_node.id)
                        encode_message(g, comp_node)
                        prev_node = comp_node

                    if layer["comm_type"].upper() != "NONE" and layer["comm_size"] > 0:
                        comm_node = self.get_node(
                            f"COMM_COLL_NODE_{layer['name']}_{layer['comm_type']}",
                            COMM_COLL_NODE,
                        )
                        comm_node.attr.append(
                            ChakraAttr(name="comm_type", int64_val=self.get_comm_type(layer["comm_type"]))
                        )
                        comm_node.attr.append(ChakraAttr(name="comm_size", int64_val=layer["comm_size"]))
                        if comp_node is not None:
                            comm_node.data_deps.append(comp_node.id)
                        elif prev_node is not None:
                            comm_node.data_deps.append(prev_node.id)
                        encode_message(g, comm_node)
                        prev_node = comm_node
