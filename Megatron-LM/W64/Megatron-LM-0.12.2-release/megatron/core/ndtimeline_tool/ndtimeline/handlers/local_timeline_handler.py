################################################################################
#
# Copyright 2023 ByteDance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
################################################################################

import json
from typing import List, Dict, Any, Set, Deque, Optional
from collections import deque

import torch

from .chrome_trace_event import CompleteEvent, ThreadMetadataEvent, ProcessMetadataEvent
from ..world_info import WorldInfo
from ..variables import NDTIMELINE_FLUSH_SEPCIAL
from .handler_base import NDHandler
from .parser_handler import parse_record, DeviceTimerStreamRecord
import os
import torch.distributed as dist
import json
from collections import OrderedDict
from ..stack import merge_perfetto_files

# thread_index_table

# metrics major_metrics index 0, index_name = main
# key - value, value 为元组
# {'forward-compute':(0, 'main')}
# tab --- thread_sort_index
def build_thread_index_table(tab, metrics, index, index_name):
    for m in metrics:
        tab[m] = (index, index_name)
# index = 0
major_metrics = {
    "forward-compute",
    "backward-compute",
    "embedding-grads-all-reduce",

}
# index = 4
tp_stream_metrics = {
    "tp-allreduce",
    "tp-allgather",
    "tp-reducescatter",
    "layernorm-grads-all-reduce",
}
# index =5
dp_stream_metrics = {
    "grads-reduce-scatter",
    "params-all-gather",
    "separate-grads-all-reduce",
    "grads-reduce-scatter-nonoverlapping",
    "params-all-gather-nonoverlapping",
}
# index = 3
pp_batch_stream_metrics = {
    "backward-send-backward-recv",
    "backward-send-forward-recv",
    "forward-send-backward-recv",
    "forward-send-forward-recv",
    "forward-backward-send-forward-backward-recv",
    # "cross-mesh-recv",
    # "cross-mesh-send",
}
# index = 1
pp_forward_stream_metrics = {
    "forward-recv", 
    "backward-send", 
}
# index = 2
pp_backward_stream_metrics = {
    "forward-send",                            
    "backward-recv", 
}
#index = 6
optimizer_metrics ={
    "optimizer-copy-to-main-grad",
    "optimizer-unscale-and-check-inf",
    "optimizer",
    "optimizer-inner-step",
    "optimizer-copy-main-to-model-params",
    "optimizer-clip-main-grad",
    "optimizer-count-zeros",

}
thread_sort_index = {}
build_thread_index_table(thread_sort_index, major_metrics, 0, "main")
build_thread_index_table(thread_sort_index, pp_forward_stream_metrics, 1, "pp ->")
build_thread_index_table(thread_sort_index, pp_backward_stream_metrics, 2, "pp <-")
build_thread_index_table(thread_sort_index, pp_batch_stream_metrics, 3, "pp send/recv")
build_thread_index_table(thread_sort_index, tp_stream_metrics, 4, "tp collective")
build_thread_index_table(thread_sort_index, dp_stream_metrics, 5, "dp collective")
build_thread_index_table(thread_sort_index, optimizer_metrics, 6, "optimizer_metrics")
sort_index_other = 7
index_name_other = "other"


events = []
tid_names = {}  # tid -> (pid, name)

MAX_UINT64 = 18446744073709551615
NEGTIVE_ONE = -1


class LocalTimelineNDHandler(NDHandler):
    def __init__(self, n_rank_per_host: int, merge_flag: bool, merge_output: str):
        super().__init__(ignore_metrics=[])
        if n_rank_per_host is None:
            n_rank_per_host = torch.cuda.device_count()
        self.merge_flag = merge_flag
        self.merge_output = merge_output
        self.n_rank_per_host = n_rank_per_host

        self.nodes = int(os.getenv('NUM_NODES', 1))
        # print(f"NUM_NODES: {self.nodes}")
        self.n_rank = self.n_rank_per_host * self.nodes
        # print(f"N_RANKS: {self.n_rank}")

    
        self.rank2buffer: List[List[DeviceTimerStreamRecord]] = [[] for _ in range(self.n_rank)]
        self.rank2steps: List[Deque[Set[int]]] = [deque(set() for _ in range(1)) for _ in range(self.n_rank)]
        print("len(rank2steps[i]) = ",len(self.rank2steps[1]))
        # self.rank2steps = [
        #     deque([set()]),  # rank 0
        #     deque([set()]),  # rank 1
        #     deque([set()]),  # rank 2
        #     deque([set()])   # rank 3
        # ]
        #self.rank2steps[0][-1].add(1)  

    def dump_records(self,machine_id):
        output_ranks = set()
        events = []
        min_step, max_step = MAX_UINT64, NEGTIVE_ONE
        
        #buffer = [record for rank in range(self.n_rank) for record in self.rank2buffer[rank]]
        #for rank in range(self.n_rank)
          #for record in self.rank2buffer[rank]
        '''
        if machine_id == 0:
            buffer = [record for rank in range(8) for record in self.rank2buffer[rank]]
            filename = "trace_node0"
        elif machine_id == 1:
            buffer = [record for rank in range(8,16) for record in self.rank2buffer[rank]]
            filename = "trace_node0"
        else :
            print("Get buffer false")
        '''
        
        tracer_file_head = "ndtimeline_trace_node"
        if machine_id >=0 and machine_id < self.nodes:
            start_rank = machine_id * self.n_rank_per_host
            end_rank = start_rank + self.n_rank_per_host
            buffer = [record for rank in range(start_rank,end_rank) for record in self.rank2buffer[rank]]
            filename = tracer_file_head + f"{machine_id}.json"
        else:
            print("Invalid machine_id or Get buffer false")
            return
        
 
    
        i = 0
        for record in buffer:
            i = i + 1
            metric, step, rank, dp_rank = record.metric, record.step, record.rank, record.dp_rank
            #print(f"i: {i}, rank: {rank}, dp_rank: {dp_rank}, metric:{metric}")
            if step < 0:
                continue
            min_step = min(min_step, step)
            max_step = max(max_step, step)
            output_ranks.add((dp_rank, rank))
            sort_index, index_name = thread_sort_index.get(metric, (sort_index_other, index_name_other))
            #print(f"sort_index: {sort_index}, index_name: {index_name}")
            tid = rank * 10 + sort_index  # 
            tid_names[tid] = (dp_rank, f"rank[{rank}] {index_name}")
            for ts, dur in zip(record.start_ts, record.duration): #
                args = {
                    "rank": rank,
                    "step": step,
                    "tp": record.tp_rank,
                    "pp": record.pp_rank,
                }
                ev = CompleteEvent(name=metric, cat=metric, pid=dp_rank, tid=tid, ts=ts * 1e6, dur=dur * 1e6, args=args)
                events.append(ev) 
        

        for tid, (dp_rank, name) in tid_names.items():
            ev = ThreadMetadataEvent(
                pid=dp_rank,
                tid=tid,  #id
                sort_index=tid, #sort-index
                thread_name=name, #id-name
            )
            events.append(ev)
        
        for dp_rank in {dp_rank for dp_rank, _ in output_ranks}:
            ev = ProcessMetadataEvent(pid=dp_rank, sort_index=dp_rank, process_name=f"dp rank[{dp_rank}]")
            events.append(ev)
        
        spans = []
        for ev in events:
            spans.extend(ev.to_objects())
    
    
        with open(filename, "w") as f:
            # print("json exist")
            json.dump(spans, f)

        output_file = self.merge_output
        if machine_id == self.nodes -1 and machine_id >0 and self.merge_flag:
            files_to_merge = [tracer_file_head + f"{i}.json" for i in range(self.nodes)]
            merge_perfetto_files(files_to_merge, output_file)
                    


    def call_impl(
        self,
        metric_name: str,
        elapsed: float,
        recent_elapsed_raw_parts: List[float],
        recent_since_start_raw_parts: List[float],
        tags: List[Dict[str, Any]],
        step_range: range,
        world_info: WorldInfo,
        extra: Dict[str, Any],
    ) -> Any:
        rank = world_info["rank"]
        # print(f"metric_name = {metric_name}, rank = {rank}")

       
        machine_id = 0
        if metric_name == NDTIMELINE_FLUSH_SEPCIAL:
            self.rank2steps[rank].append(set())
            
            # print("len(self.ranksteps[1]) = ",len(self.rank2steps[1]))
            # print("len(self.ranksteps[2]) = ",len(self.rank2steps[2]))
            # print("len(self.ranksteps[3]) = ",len(self.rank2steps[3]))
            # print("len(self.ranksteps[4]) = ",len(self.rank2steps[4]))
            # print("len(self.ranksteps[5]) = ",len(self.rank2steps[5]))
            # print("len(self.ranksteps[6]) = ",len(self.rank2steps[6]))
            # print("len(self.ranksteps[7]) = ",len(self.rank2steps[7]))
            machine_id = rank // self.n_rank_per_host
            if all(len(self.rank2steps[i]) == len(self.rank2steps[rank]) for i in range (machine_id*self.n_rank_per_host,(machine_id+1)*self.n_rank_per_host)):
                machine_id = rank // self.n_rank_per_host
                # print(" machine_id = ",machine_id)
                new_rank2buffer: List[List[DeviceTimerStreamRecord]] = [[] for _ in range(self.n_rank_per_host)] 
                for rank in range(machine_id*self.n_rank_per_host,(machine_id+1)*self.n_rank_per_host): # 0,8;  8,16; ...
                        new_rank2buffer[rank - machine_id*self.n_rank_per_host] = [
                            record.copy()
                            for record in self.rank2buffer[rank]
                            if record.step not in self.rank2steps[rank][0]
                        ]
                        self.rank2buffer[rank] = [
                            record for record in self.rank2buffer[rank] if record.step in self.rank2steps[rank][0]
                        ]
                self.dump_records(machine_id)
                #print("len(self.rankstep2[rank]) = ",len(self.rank2steps[rank]))   #2

                for rank_in_machine in range(self.n_rank_per_host):
                    rank_global = machine_id * self.n_rank_per_host + rank_in_machine
                    self.rank2buffer[rank_global] = new_rank2buffer[rank_in_machine]

                for rank_in_machine in range(self.n_rank_per_host):
                    rank_global = machine_id * self.n_rank_per_host + rank_in_machine
                    if self.rank2steps[rank_global]:  
                             self.rank2steps[rank_global].popleft()
                #print("len(self.rankstep3[rank]) = ",len(self.rank2steps[rank]))   #1

        else:
        # assume local_rank is in [0...n_rank_per_device-1]
            records = parse_record(
                metric_name,
                elapsed,
                recent_elapsed_raw_parts,
                recent_since_start_raw_parts,
                tags,
                step_range,
                world_info,
                extra,
            )#records 
            self.rank2buffer[rank].extend(records)

            # print("len(rankste[[rank]]) = ",len(self.rank2steps[rank])) //1
            for record in records:
                self.rank2steps[rank][-1].add(record.step)      
            
            '''
            ### method1: trace for two nodes
            if rank < 8:
                if all(len(self.rank2steps[i]) == len(self.rank2steps[rank]) for i in range (8)):
                    #print("machine_id0" )
                    machine_id = 0
                    new_rank2buffer: List[List[DeviceTimerStreamRecord]] = [[] for _ in range(self.n_rank_per_host)]
                    for rank in range(8):
                    # use record.copy to avoid gc failure and memory leaking
                        new_rank2buffer[rank] = [
                            record.copy()
                            for record in self.rank2buffer[rank]
                            if record.step not in self.rank2steps[rank][0]
                        ]
                        self.rank2buffer[rank] = [
                            record for record in self.rank2buffer[rank] if record.step in self.rank2steps[rank][0]
                        ]
                    self.dump_records(machine_id)   
                    print("len(self.rankstep2[rank]) = ",len(self.rank2steps[rank]))   #2
                    for rank in range(8):
                        self.rank2buffer[rank] = new_rank2buffer[rank]
                    for rank in range(8):
                        self.rank2steps[rank].popleft()   
                    print("len(self.rankstep3[rank]) = ",len(self.rank2steps[rank]))   #1
                        
              
                            
            else:
                if all(len(self.rank2steps[i]) == len(self.rank2steps[rank]) for i in range (8,16)):
                    #print("machine_id1 ")
                    machine_id = 1
                    new_rank2buffer: List[List[DeviceTimerStreamRecord]] = [[] for _ in range(self.n_rank_per_host)]
                    for rank in range(8,16):
                    # use record.copy to avoid gc failure and memory leaking
                        new_rank2buffer[rank-8] = [
                            record.copy()
                            for record in self.rank2buffer[rank]
                            if record.step not in self.rank2steps[rank][0]
                        ]
                        self.rank2buffer[rank] = [
                            record for record in self.rank2buffer[rank] if record.step in self.rank2steps[rank][0]
                        ]
                    self.dump_records(machine_id)
                    for rank in range(8,16):
                        self.rank2buffer[rank] = new_rank2buffer[rank-8]
                    for rank in range(8,16):
                        self.rank2steps[rank].popleft()
                    
            
            ##method two:
                for rank_in_machine in range(self.n_rank_per_host):
                    rank_global = machine_id * self.n_rank_per_host + rank_in_machine
                    new_rank2buffer[rank_in_machine] = [
                            record.copy()
                            for record in self.rank2buffer[rank_global]
                            if record.step not in self.rank2steps[rank_global][0]
                        ]
                    self.rank2buffer[rank_global] = [
                          record for record in self.rank2buffer[rank_global] if record.step in self.rank2steps[rank_global][0]
                      ]

                self.dump_records(machine_id)
                 
        
                for rank_in_machine in range(self.n_rank_per_host):
                    rank_global = machine_id * self.n_rank_per_host + rank_in_machine
                    self.rank2buffer[rank_global] = new_rank2buffer[rank_in_machine]
      

                for rank_in_machine in range(self.n_rank_per_host):
                    rank_global = machine_id * self.n_rank_per_host + rank_in_machine
                    if self.rank2steps[rank_global]:  # 检查队列是否为空
                        self.rank2steps[rank_global].popleft()
        '''