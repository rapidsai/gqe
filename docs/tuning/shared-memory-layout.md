# Shared memory layout

The node manager creates one shared memory segment that its task managers map. Choose how the segment is divided into arenas, and where its pages are placed, with the node manager option `--shmem-policy`.

## Policies

- `single_arena_unplaced` (default): One arena, placed by first touch.
- `per_node_arenas_bound_overflow`: One arena bound to each permitted CPU-bearing NUMA node. Allocations try the calling thread's node first, then other nodes in increasing NUMA distance.
- `strict_node_bound`: One arena bound strictly to the nodes given with `--shmem-nodes`, such as `--shmem-nodes 0` or `--shmem-nodes 0,2-3`. Pages of the arena are never placed outside these nodes. The header at the start of the segment is not bound.

For example, to bind the segment to NUMA nodes 0 and 2:

```bash
./build/src/node_manager/gqe_node_manager \
  --address 127.0.0.1 \
  --port 50051 \
  --num-gpus 1 \
  --task-manager-binary ./build/src/task_manager/gqe_task_manager \
  --shmem-policy strict_node_bound \
  --shmem-nodes 0,2
```

`--shmem-nodes` is required by `strict_node_bound` and rejected by every other policy.

## Limits of the bound policies

With `per_node_arenas_bound_overflow`, each allocation must fit within one arena. Free space across arenas cannot be combined for a single allocation. For example, a 64 GiB segment on two CPU-bearing NUMA nodes has roughly 32 GiB per arena, so a 40 GiB allocation fails even when the segment is empty.

With `strict_node_bound`, every node in `--shmem-nodes` must be a permitted CPU-bearing node. A single allocation is limited to the arena, which is the segment without its header.

With several nodes, the segment stays inside the set but is not spread across it. The kernel places each page on the allowed node closest to the CPU that touches it first and uses the other nodes only when that node is full. In a measured run with `--shmem-nodes 0,1`, all of a 32 GiB segment landed on node 0. Choose a single node when you need the segment on a specific node.

## Segment size

Set the segment size with `GQE_MAX_TASK_MANAGER_MEMORY`. Without it, the node manager uses the smaller of two bounds:

- 99% of the free space in `/dev/shm`.
- 90% of the memory of the permitted CPU-bearing NUMA nodes. With `strict_node_bound`, this is 90% of the free memory of the nodes in `--shmem-nodes` instead.

If the free memory of those nodes is smaller than the segment, the node manager fails at startup instead of falling back to other nodes. The check reads the free memory once. Memory that other processes take afterwards can still make populating the segment fail or trigger the out-of-memory killer.
