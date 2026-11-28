#pragma once

#include <cuda_runtime.h>

#include "bench_common.hpp"
#include "gpu/cuda_check.hpp"
#include "gpu/cuda_event.hpp"

// The GPU clocks of the benchmarks, next to bench_common.hpp's timeOnHost and timeBuildOnce. A kernel launch
// returns before the GPU has done the work, so each clock says what it waits for. Include only with CUDA.

namespace bench
{
	// The GPU's own time for the work launch() queues, from CUDA events directly around it. Nothing on the host
	// side is included, so launch() should not allocate (cudaMalloc would leave the GPU idle between the events).
	template <typename Launch>
	double timeOnGpu(Launch const& launch)
	{
		gpu::CudaEvent start{};
		gpu::CudaEvent stop{};
		start.record();
		launch();
		stop.record();
		return gpu::elapsedSeconds(start, stop);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The host clock from before build() until the GPU has finished all it queued (cudaDeviceSynchronize):
	// allocation and launches included. build() returns what it built on the device, which is freed (cudaFree)
	// after the clock stops: a build once keeps its result.
	template <typename Build>
	double timeUntilGpuDone(Build const& build)
	{
		Clock::time_point const start = Clock::now();
		[[maybe_unused]] auto const result = build();
		gpu::checkCuda(cudaDeviceSynchronize());
		return secondsSince(start);
	}
}  // namespace bench
