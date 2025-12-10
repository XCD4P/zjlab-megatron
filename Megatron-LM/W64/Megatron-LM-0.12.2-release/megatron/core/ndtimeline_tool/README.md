## 1 An example  How to add custom metric scraping operations? ex tp-allgather
## 1.1  quick start
add argument: 
--NDtimeline:  if set, meaning to  use ndtimeline_tool to scrap the trace. 
--NDtimeline_merge: if set, merge muti nodes's trace.json to one trace.json.
--NDtimeline_merge_output, the name of the merge file,set deafult,if you want to modify, just modify arguments.py.  

## 1.2 api
-Define the relationship between between the timing decorator and the scraping operation
     -line in ndtimeline/predefined.py
     -ex:TP_Allgther= "tp-allgather"
     -the former stands for timing decorator name, the latter represents scraping operation

## 1.3 Register-timing-decorator
-Using init_ndtimers to inject Metrics, the injected metrics means to register timing decorator for sraping operation
     -line in ndtimeline/api.py
     -ex:DeviceTimerMeta(TP_Allgather, is_cpu_op=False, step_getter=step_getter)


## 1.4 building relectionship between scraping operation and timing-decorator
-If we want to add a new scraping operation, we also need to define that operation within the corresponding metric set. Each set corresponds to different training stages or operation types, and these metric sets are used to generate trace diagrams (trace graphs) for monitoring and analyzing the performance of various stages during training.
     -line in ndtimeline/handlers/local_timeline_handler.py
     -ex:pp_forward_stream_metrics = {"forward-recv","backward-send", } 
     -thats means pp_forward_stream_metrics including "forward-recv" and "backward-send" scraping operation,which is 	   consistent with the generated trace diagram. 

## 1.5 using-timing-decorator
-Adding timing decorator to repalce timer-log.
        #for example - Update params from main params.
        with ndtimeit_p2p(Optimizer_Copy_main_to_Model_Params,dist.group.WORLD,None,batch_p2p_comm):
            self._copy_main_params_to_model_params()
        to repalce
	'''
        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()
        '''

### 2 Principles of NDtimeline Scraping?
## 2.1 one node
- For each rank, the final operation is "special". ex: rank0: forward-compute > forward-end > ....> Special.

- In the begining,Allocate rank2step and rank2buffer for each rank to store the set of steps that have been processed on each rank.
   - As ranks progress through different scraping operations, rank2step adds corresponding scraping operation information.
	# self.rank2steps = [
        #     deque([set()]),  # rank 0      len: 1
        #     deque([set()]),  # rank 1      len: 1
        #     deque([set()]),  # rank 2      len: 1
        #     deque([set()])   # rank 3      len: 1 
        # ]
- If a certain rank has not reached the "special" state, indicating that it has not completed running, perform the "records" operation to save the parsing results in the corresponding rank's rank2buffer and rank2step.
   - Rank2buffer and Rank2step records different scraping operations args for each rank.

-  Until all ranks have reached the "special" state, indicating that they have all completed running.
   - When this condition is met, self.rank2steps[rank].append(set()), which means an empty set is added to rank2steps for each rank, resulting in len(rank2step[rank]) changing from 1 to 2.
   - the condition for this is that all ranks have the same length of rank2step[], or all are equal to 2 (however, al   l equal to 2 sometimes causes errors, so being the same is more reliable).
   - At this point, start dumping the results collected by rank2step and rank2buffer 
	using dump_records() to trace json
 
## 1.2 muti nodes
- For muti nodes, the Basic Principles As described above.
- Here, we achieve this by setting global variables and configuring attribute offsets, ensuring that each node generates its corresponding ndtimeline-trace file, named node0 and node1.
   -ex for rank <8 :.....record+generator-json    ; 
      -for rank <16: ....record+generator-json,but need to offset :
	-new_rank2buffer[rank-8]=[],self.rank2buffer[rank] 	    = new_rank2buffer[rank-8]
- Finally, we use track.py to merge the trace files from the two nodes based on events.
	


## Below is the official introduction of NDTimeline
## https://github.com/volcengine/veScale/tree/main/vescale/ndtimeline
## ndtimeline (N-Dimension Timeline)

## 1 Why ndtimeline?

- When training LLM (Large Language Models) on an extremely large scale, several challenges need to be overcome:

    - Sink nodes (i.e. stragglers) tend to initiate CUDA kernels slowly, significantly reducing training efficiency.
    - Traditional tools such as torch profile/nsys can only offer information within one physical node, whereas communication occurs among multiple or even thousands of nodes.
    - Although torch profile can provide details about training, it comes at a considerable cost, making it impractical to be constantly enabled. The large size of the tracing file is also a significant issue, making analysis difficult.

- We require a mechanism to jointly collect and visualize training details across numerous nodes with low costs and a small tracing log to effectively detect stragglers and confirm the training status.

## 2 What is ndtimeline?
### Insights
- With `CUDA Events` provided by device, we can record durations of interesting parts.
- We can utilize a reference `CUDA Event` as a clock with a Unix timestamp, allowing comparisons between events to provide a full span that includes both the starting time and duration.
- Clocks among different nodes are challenging to synchronize precisely, but we can simulate a global clock through communication to offer a consistent view of spans.
- To minimize overhead, we can record events in multiple stages and flush them in another thread at specific intervals
- To maximize flexibility, `ndtimeline` exposes handlers for users to inject during pre and post metric processing and perform any desired operations.
- As metric collectors are located in each training process, they ensure the same semantics as parallelism on each rank, facilitating the easy extension of ndtimeline when new types of parallelism are introduced.

## 3  How to use ndtimeline?
- Both **Higher** and **Lower** api are provided
  - `ndtimeline.api` provides three key higher apis: `init_ndtimers`, `wait` and `flush`
    - `init_ndtimers` Metrics injected in vescale are predefined in `ndtimeline.predefined`. The method for processing metrics, named as `NDHandler` defined in `ndtimeline.handlers`, can also be initialized using init_ndtimers.
    - `wait` ensures that metrics are flushed and should be called at the end of main.py.
    - `flush` flushes the collected metrics and calibrates the simulated global clock.
  - `ndtimeline.api` provides another two api: `inc_step` and `set_global_step`
    - They are introduced to align with the traditional approach for maintaining the global step instead of a `global_step_getter` function.
- **Lower** api are rather complex
  - Investigate `ndtimeline.timer.NDTimerManager` and `ndtimeline.sock_streamer.NDtimelineStreamer` to understand how to use them.
