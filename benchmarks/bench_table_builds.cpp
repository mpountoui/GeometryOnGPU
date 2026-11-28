#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "bench_common.hpp"
#include "bench_gpu.hpp"
#include "bench_table_builds.hpp"
#include "geom/basis_table.hpp"
#include "geom/curve_table.hpp"
#include "geom/inverse_span_lengths.hpp"
#include "geom/nurbs_curve.hpp"
#include "geom/span_lookup.hpp"
#include "gpu/basis_table_gpu.hpp"
#include "gpu/cuda_check.hpp"
#include "gpu/curve_table_gpu.hpp"
#include "gpu/device_buffer.hpp"
#include "gpu/inverse_span_lengths_gpu.hpp"
#include "gpu/span_lookup_gpu.hpp"

// Part of the bench_precompute executable: each table's build on one CPU thread against the GPU, one
// comparison (the same work on both, float and double) per printed row: as a rebuild (memory allocated
// beforehand: CPU fill functions) and as a build once (allocating inside: CPU constructors), the GPU with
// or without the copies to and from CPU memory, and the first build of each type (float's basis table runs
// before any other CUDA call, so it also shows the cost of starting CUDA). The printed legend explains the
// rows; results in docs/benchmarks.md.

namespace
{
	using bench::bestOf;
	using bench::formatMicroseconds;
	using bench::kMinSeconds;
	using bench::kRuns;
	using bench::makeBenchmarkCurve;
	using bench::timeBuildOnce;
	using bench::timeCpuBuildOnce;
	using bench::timeOnGpu;
	using bench::timeOnHost;
	using bench::timeUntilGpuDone;
	using bench::withThousands;
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Each printed row compares the same work on the CPU and the GPU:
	//   Rebuild:    all memory (host and device) allocated before the clock starts, as in a program that
	//               rebuilds a table into reused memory; the CPU uses the fill functions;
	//   Build once: everything allocated inside the timed region, as for a table built once; the CPU uses
	//               the constructors, the GPU cudaMallocs its buffers and downloads into new host vectors;
	// the GPU either for the computation only (inputs already on the device) or with the copies to and from
	// CPU memory. The resulting table is never freed in a timed region (it is what the caller keeps), but
	// a build once's temporaries are: the CPU CurveTable(curve) frees its BasisTable inside, the GPU incl.
	// copies cudaFrees all its device buffers (the result is the downloaded host table). Allocating large
	// host memory costs page faults that depend on what the program allocated and freed before (glibc), so
	// build once varies more.
	
	// The same work timed on the CPU and the GPU, in seconds: one printed row.
	struct CpuGpu
	{
		double cpuSeconds{};
		double gpuSeconds{};
	};
	
	// The rows the basis table, the 1 / h array and the span lookup have in common (bestOf, except the first
	// build), in the printed order.
	struct BuildTimes
	{
		CpuGpu rebuildCompute{};        // CPU fill function vs the kernel alone (CUDA events)
		CpuGpu rebuildWithCopies{};     // CPU fill function vs upload knots, kernel, download into existing memory
		CpuGpu buildOnceCompute{};      // CPU build vs the GPU build until done (knots already on the device)
		CpuGpu buildOnceWithCopies{};   // CPU build vs allocate and upload knots, build, download into new host memory
		CpuGpu firstBuild{};            // the same, the type's first time (float's basis table: also starts CUDA)
	};
	
	struct BasisTableTimes
	{
		BuildTimes rows{};
		double difference{};            // largest |GPU - CPU| over all coefficients
	};
	
	// The curve table rows of one type (bestOf, except the first build), in the printed order. The curve
	// kernel only does stage 2 (basis table -> curve table), so stage 2 has its own row.
	struct CurveTableTimes
	{
		CpuGpu stage2BuildOnceCompute{};   // CPU CurveTable(basis, points) vs buildCurveTableOnDevice until done
		CpuGpu buildOnceWithCopies{};      // CPU CurveTable(curve) vs allocate and upload, both builds, download into a new vector
		CpuGpu firstBuild{};               // the same, the type's first time (loads the curve kernel)
		double difference{};               // largest |GPU - CPU| over all coefficient components
	};
	
	struct InverseSpanLengthTimes
	{
		BuildTimes rows{};
		std::size_t differingValues{};  // values that differ from the CPU's; should be 0
	};
	
	struct SpanLookupTimes
	{
		BuildTimes rows{};
		std::size_t differingCells{};   // cells whose span differs from the CPU's; should be 0
	};
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The build once rows, from three builds that each return what they built: on the CPU, on the GPU from knots
	// already there (gpuBuild(deviceKnots)), and on the GPU with the copies, into new host memory. The first build
	// comes first, so that it pays for loading the kernel (float's basis table, the program's first CUDA call, also
	// for starting CUDA); the knots are uploaded only after it, for the same reason.
	template <std::floating_point T, typename CpuBuild, typename GpuBuild, typename GpuBuildWithCopies>
	void measureBuildOnceRows(std::span<T const> knots, CpuBuild const& cpuBuild, GpuBuild const& gpuBuild, GpuBuildWithCopies const& gpuBuildWithCopies, BuildTimes& t)
	{
		t.firstBuild.gpuSeconds = timeBuildOnce(gpuBuildWithCopies);
		double const cpuSeconds = bestOf([&] { return timeBuildOnce(cpuBuild); });
		gpu::DeviceBuffer<T> const deviceKnots{knots};
		t.buildOnceCompute = {cpuSeconds, bestOf([&] { return timeUntilGpuDone([&] { return gpuBuild(deviceKnots); }); })};
		t.buildOnceWithCopies = {cpuSeconds, bestOf([&] { return timeBuildOnce(gpuBuildWithCopies); })};
		t.firstBuild.cpuSeconds = cpuSeconds;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The rebuild rows, from three fills into memory the caller allocated before: on the CPU, the kernel alone,
	// and the kernel with the copies (upload the knots, download the result into existing host memory).
	template <typename CpuFill, typename GpuFill, typename GpuFillWithCopies>
	void measureRebuildRows(CpuFill const& cpuFill, GpuFill const& gpuFill, GpuFillWithCopies const& gpuFillWithCopies, BuildTimes& t)
	{
		double const cpuSeconds = bestOf([&] { return timeOnHost(cpuFill); });
		t.rebuildCompute = {cpuSeconds, bestOf([&] { return timeOnGpu(gpuFill); })};
		t.rebuildWithCopies = {cpuSeconds, bestOf([&] { return timeOnHost(gpuFillWithCopies); })};
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	template <std::floating_point T>
	double maxDifference(std::span<T const> a, std::span<T const> b)
	{
		double result = 0.0;
		for (std::size_t k = 0; k < a.size(); ++k)
		{
			result = std::max(result, std::abs(static_cast<double>(a[k]) - static_cast<double>(b[k])));
		}
		return result;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The largest |a - b| over the four components x, y, z, w of all points.
	template <std::floating_point T>
	double maxComponentDifference(std::span<geom::Point4<T> const> a, std::span<geom::Point4<T> const> b)
	{
		auto const difference = [](T u, T v) { return std::abs(static_cast<double>(u) - static_cast<double>(v)); };
		double result = 0.0;
		for (std::size_t k = 0; k < a.size(); ++k)
		{
			result = std::max({result, difference(a[k].x, b[k].x), difference(a[k].y, b[k].y), difference(a[k].z, b[k].z), difference(a[k].w, b[k].w)});
		}
		return result;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// How many values differ between two arrays of the same size.
	template <typename Value>
	std::size_t countDiffering(std::span<Value const> a, std::span<Value const> b)
	{
		std::size_t count = 0;
		for (std::size_t k = 0; k < a.size(); ++k)
		{
			count += (a[k] != b[k]) ? 1 : 0;
		}
		return count;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A basis table built on the GPU and downloaded into new host vectors, as a one-off build would: allocate
	// and upload the knots, build, download. The device buffers are temporaries, freed (cudaFree) on return.
	template <std::floating_point T>
	std::vector<T> buildBasisTableViaGpu(int degree, std::span<T const> knots)
	{
		gpu::DeviceBuffer<T> const deviceKnots{knots};
		gpu::DeviceBasisTable<T> const table = gpu::buildBasisTableOnDevice<T>(degree, deviceKnots);
		return table.coefficients.download();
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The build once rows of the basis table. The GPU's result is compared with cpuTable.
	template <std::floating_point T>
	void measureBasisBuildOnce(geom::NurbsCurve<T> const& curve, geom::BasisTable<T> const& cpuTable, BasisTableTimes& t)
	{
		auto const cpuBuild = [&curve] { return geom::BasisTable<T>(curve); };
		auto const gpuBuild = [&curve](gpu::DeviceBuffer<T> const& knots) { return gpu::buildBasisTableOnDevice<T>(curve.degree(), knots); };
		auto const gpuBuildWithCopies = [&curve] { return buildBasisTableViaGpu<T>(curve.degree(), curve.knots()); };
		measureBuildOnceRows<T>(curve.knots(), cpuBuild, gpuBuild, gpuBuildWithCopies, t.rows);
		t.difference = std::max(t.difference, maxDifference<T>(cpuTable.coefficients(), gpuBuildWithCopies()));
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The rebuild rows of the basis table, with all host and device memory allocated here, before timing. The
	// GPU's last result is compared with cpuTable.
	template <std::floating_point T>
	void measureBasisRebuild(geom::NurbsCurve<T> const& curve, geom::BasisTable<T> const& cpuTable, BasisTableTimes& t)
	{
		std::vector<T> host(cpuTable.coefficients().size());
		gpu::DeviceBuffer<T> deviceKnots{curve.knots()};
		gpu::DeviceBasisTable<T> table = gpu::allocateBasisTableOnDevice<T>(curve.degree(), curve.knots().size());
		auto const cpuFill = [&] { geom::fillBasisTable<T>(curve.degree(), curve.knots(), host); };
		auto const gpuFill = [&] { gpu::fillBasisTableOnDevice<T>(deviceKnots, table); };
		auto const gpuFillWithCopies = [&] { deviceKnots.upload(curve.knots()); gpuFill(); table.coefficients.download(std::span<T>(host)); };
		measureRebuildRows(cpuFill, gpuFill, gpuFillWithCopies, t.rows);
		t.difference = std::max(t.difference, maxDifference<T>(cpuTable.coefficients(), host));
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Build once first: it times the first build. cpuTable is the reference the GPU results are compared with.
	template <std::floating_point T>
	BasisTableTimes measureBasisTable(int degree, std::size_t numKnots)
	{
		geom::NurbsCurve<T> const curve = makeBenchmarkCurve<T>(degree, numKnots);
		geom::BasisTable<T> const cpuTable(curve);
		BasisTableTimes t{};
		measureBasisBuildOnce<T>(curve, cpuTable, t);
		measureBasisRebuild<T>(curve, cpuTable, t);
		return t;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A curve table built on the GPU and downloaded into a new host vector, as a one-off build would: allocate
	// and upload knots and points, both builds, download. The device buffers (inputs, basis table, curve
	// table) are temporaries, freed (cudaFree) on return.
	template <std::floating_point T>
	std::vector<geom::Point4<T>> buildCurveTableViaGpu(geom::NurbsCurve<T> const& curve)
	{
		gpu::DeviceBuffer<T> const deviceKnots{curve.knots()};
		gpu::DeviceBuffer<geom::Point4<T>> const devicePoints{curve.weightedControlPoints()};
		gpu::DeviceBasisTable<T> const basis = gpu::buildBasisTableOnDevice<T>(curve.degree(), deviceKnots);
		gpu::DeviceCurveTable<T> const table = gpu::buildCurveTableOnDevice<T>(basis, devicePoints);
		return table.coefficients.download();
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The GPU build once rows. The first build comes first (it loads the curve kernel). The GPU's result is
	// compared with cpuTable.
	template <std::floating_point T>
	void measureCurveGpuBuildOnce(geom::NurbsCurve<T> const& curve, geom::CurveTable<T> const& cpuTable, CurveTableTimes& t)
	{
		auto const gpuBuildWithCopies = [&curve] { return buildCurveTableViaGpu<T>(curve); };
		t.firstBuild.gpuSeconds = timeBuildOnce(gpuBuildWithCopies);
		t.buildOnceWithCopies.gpuSeconds = bestOf([&] { return timeBuildOnce(gpuBuildWithCopies); });
		t.difference = std::max(t.difference, maxComponentDifference<T>(cpuTable.coefficients(), gpuBuildWithCopies()));
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// All CPU rows. Stage 2 is the CurveTable constructor from a basis table built before.
	template <std::floating_point T>
	void measureCurveCpu(geom::NurbsCurve<T> const& curve, geom::BasisTable<T> const& basis, CurveTableTimes& t)
	{
		auto const stage2 = [&] { return geom::CurveTable<T>(basis, curve.weightedControlPoints()); };
		t.stage2BuildOnceCompute.cpuSeconds = bestOf([&] { return timeBuildOnce(stage2); });
		t.buildOnceWithCopies.cpuSeconds = bestOf([&] { return timeCpuBuildOnce<geom::CurveTable<T>>(curve); });
		t.firstBuild.cpuSeconds = t.buildOnceWithCopies.cpuSeconds;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The stage 2 row, from a basis table and points already on the GPU. The basis table is built once and
	// waited for, so that its kernel does not run into the first timed build.
	template <std::floating_point T>
	void measureCurveGpuFromDevice(geom::NurbsCurve<T> const& curve, CurveTableTimes& t)
	{
		gpu::DeviceBuffer<T> const deviceKnots{curve.knots()};
		gpu::DeviceBuffer<geom::Point4<T>> const devicePoints{curve.weightedControlPoints()};
		gpu::DeviceBasisTable<T> const basis = gpu::buildBasisTableOnDevice<T>(curve.degree(), deviceKnots);
		gpu::checkCuda(cudaDeviceSynchronize());
		auto const stage2 = [&] { return gpu::buildCurveTableOnDevice<T>(basis, devicePoints); };
		t.stage2BuildOnceCompute.gpuSeconds = bestOf([&] { return timeUntilGpuDone(stage2); });
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The GPU build once first: it times the first build. cpuTable is the reference the GPU results are
	// compared with.
	template <std::floating_point T>
	CurveTableTimes measureCurveTable(int degree, std::size_t numKnots)
	{
		geom::NurbsCurve<T> const curve = makeBenchmarkCurve<T>(degree, numKnots);
		geom::BasisTable<T> const cpuBasis(curve);
		geom::CurveTable<T> const cpuTable(cpuBasis, curve.weightedControlPoints());
		CurveTableTimes t{};
		measureCurveGpuBuildOnce<T>(curve, cpuTable, t);
		measureCurveCpu<T>(curve, cpuBasis, t);
		measureCurveGpuFromDevice<T>(curve, t);
		return t;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The 1 / h array built on the GPU and downloaded into a new host vector, as a one-off build would. The
	// device buffers are temporaries, freed (cudaFree) on return.
	template <std::floating_point T>
	std::vector<T> buildInverseSpanLengthsViaGpu(int degree, std::span<T const> knots)
	{
		gpu::DeviceBuffer<T> const deviceKnots{knots};
		gpu::DeviceBuffer<T> const inverseSpanLengths = gpu::buildInverseSpanLengthsOnDevice<T>(degree, deviceKnots);
		return inverseSpanLengths.download();
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The build once rows of the 1 / h array. The GPU's result is compared with reference.
	template <std::floating_point T>
	void measureInverseSpanLengthsBuildOnce(geom::NurbsCurve<T> const& curve, std::span<T const> reference, InverseSpanLengthTimes& t)
	{
		auto const cpuBuild = [&curve] { return geom::buildInverseSpanLengths<T>(curve.degree(), curve.knots()); };
		auto const gpuBuild = [&curve](gpu::DeviceBuffer<T> const& knots) { return gpu::buildInverseSpanLengthsOnDevice<T>(curve.degree(), knots); };
		auto const gpuBuildWithCopies = [&curve] { return buildInverseSpanLengthsViaGpu<T>(curve.degree(), curve.knots()); };
		measureBuildOnceRows<T>(curve.knots(), cpuBuild, gpuBuild, gpuBuildWithCopies, t.rows);
		t.differingValues = t.differingValues + countDiffering<T>(reference, gpuBuildWithCopies());
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The rebuild rows of the 1 / h array, with all host and device memory allocated here, before timing. The
	// GPU's last result is compared with reference.
	template <std::floating_point T>
	void measureInverseSpanLengthsRebuild(geom::NurbsCurve<T> const& curve, std::span<T const> reference, InverseSpanLengthTimes& t)
	{
		std::vector<T> host(reference.size());
		gpu::DeviceBuffer<T> deviceKnots{curve.knots()};
		gpu::DeviceBuffer<T> inverseSpanLengths(host.size());
		auto const cpuFill = [&] { geom::fillInverseSpanLengths<T>(curve.degree(), curve.knots(), host); };
		auto const gpuFill = [&] { gpu::fillInverseSpanLengthsOnDevice<T>(curve.degree(), deviceKnots, inverseSpanLengths); };
		auto const gpuFillWithCopies = [&] { deviceKnots.upload(curve.knots()); gpuFill(); inverseSpanLengths.download(std::span<T>(host)); };
		measureRebuildRows(cpuFill, gpuFill, gpuFillWithCopies, t.rows);
		t.differingValues = t.differingValues + countDiffering<T>(reference, host);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Build once first: it times the first build.
	template <std::floating_point T>
	InverseSpanLengthTimes measureInverseSpanLengths(int degree, std::size_t numKnots)
	{
		geom::NurbsCurve<T> const curve = makeBenchmarkCurve<T>(degree, numKnots);
		std::vector<T> const reference = geom::buildInverseSpanLengths<T>(degree, curve.knots());
		InverseSpanLengthTimes t{};
		measureInverseSpanLengthsBuildOnce<T>(curve, reference, t);
		measureInverseSpanLengthsRebuild<T>(curve, reference, t);
		return t;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A lookup table built on the GPU and downloaded into a new host vector, as a one-off build would: allocate
	// and upload the knots, build, download. The device buffers are temporaries, freed (cudaFree) on return.
	template <std::floating_point T>
	std::vector<std::uint32_t> buildSpanLookupViaGpu(geom::NurbsCurve<T> const& curve)
	{
		auto const [domainStart, domainEnd] = curve.domain();
		gpu::DeviceBuffer<T> const deviceKnots{curve.knots()};
		gpu::DeviceSpanLookup<T> const lookup = gpu::buildSpanLookupOnDevice<T>(curve.degree(), deviceKnots, domainStart, domainEnd);
		return lookup.firstSpans.download();
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The build once rows of the span lookup. The GPU's result is compared with cpuLookup.
	template <std::floating_point T>
	void measureSpanLookupBuildOnce(geom::NurbsCurve<T> const& curve, geom::SpanLookup<T> const& cpuLookup, SpanLookupTimes& t)
	{
		auto const [domainStart, domainEnd] = curve.domain();
		auto const cpuBuild = [&curve] { return geom::SpanLookup<T>(curve); };
		auto const gpuBuild = [&](gpu::DeviceBuffer<T> const& knots) { return gpu::buildSpanLookupOnDevice<T>(curve.degree(), knots, domainStart, domainEnd); };
		auto const gpuBuildWithCopies = [&curve] { return buildSpanLookupViaGpu<T>(curve); };
		measureBuildOnceRows<T>(curve.knots(), cpuBuild, gpuBuild, gpuBuildWithCopies, t.rows);
		t.differingCells = t.differingCells + countDiffering<std::uint32_t>(cpuLookup.firstSpans(), gpuBuildWithCopies());
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The rebuild rows of the span lookup, with all host and device memory allocated here, before timing. The
	// GPU's last result is compared with cpuLookup.
	template <std::floating_point T>
	void measureSpanLookupRebuild(geom::NurbsCurve<T> const& curve, geom::SpanLookup<T> const& cpuLookup, SpanLookupTimes& t)
	{
		auto const [domainStart, domainEnd] = curve.domain();
		std::vector<std::uint32_t> host(cpuLookup.firstSpans().size());
		gpu::DeviceBuffer<T> deviceKnots{curve.knots()};
		gpu::DeviceSpanLookup<T> lookup = gpu::allocateSpanLookupOnDevice<T>(curve.degree(), curve.knots().size(), domainStart, domainEnd);
		auto const cpuFill = [&] { geom::fillSpanLookup<T>(curve.degree(), curve.knots(), cpuLookup.start(), cpuLookup.cellsPerUnit(), host); };
		auto const gpuFill = [&] { gpu::fillSpanLookupOnDevice<T>(deviceKnots, lookup); };
		auto const gpuFillWithCopies = [&] { deviceKnots.upload(curve.knots()); gpuFill(); lookup.firstSpans.download(std::span<std::uint32_t>(host)); };
		measureRebuildRows(cpuFill, gpuFill, gpuFillWithCopies, t.rows);
		t.differingCells = t.differingCells + countDiffering<std::uint32_t>(cpuLookup.firstSpans(), host);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Build once first: it times the first build. cpuLookup is the reference the GPU results are compared with.
	template <std::floating_point T>
	SpanLookupTimes measureSpanLookup(int degree, std::size_t numKnots)
	{
		geom::NurbsCurve<T> const curve = makeBenchmarkCurve<T>(degree, numKnots);
		geom::SpanLookup<T> const cpuLookup(curve);
		SpanLookupTimes t{};
		measureSpanLookupBuildOnce<T>(curve, cpuLookup, t);
		measureSpanLookupRebuild<T>(curve, cpuLookup, t);
		return t;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// How the GPU compares with the CPU, in words: "14x faster" or "1.9x slower".
	std::string gpuSpeedInWords(CpuGpu const& t)
	{
		return bench::speedInWords(t.cpuSeconds, t.gpuSeconds);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// One comparison, the same work on the CPU and the GPU, for float and double side by side.
	void printComparison(std::string_view name, CpuGpu const& floats, CpuGpu const& doubles)
	{
		std::println("  {:<38}{:>9}{:>10}  {:<15}{:>9}{:>10}  {}", name, formatMicroseconds(floats.cpuSeconds), formatMicroseconds(floats.gpuSeconds), gpuSpeedInWords(floats), formatMicroseconds(doubles.cpuSeconds), formatMicroseconds(doubles.gpuSeconds), gpuSpeedInWords(doubles));
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A section title and the column headers above its comparisons.
	void printSectionHeader(std::string_view title)
	{
		std::println();
		std::println("{}", title);
		std::println("  {:<38}{:-^34}  {:-^34}", "", " float ", " double ");
		std::println("  {:<38}{:>9}{:>10}  {:<15}{:>9}{:>10}  {}", "", "CPU", "GPU", "GPU is", "CPU", "GPU", "GPU is");
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The largest |GPU - CPU| coefficient, under the GPU columns.
	void printDifferences(double floats, double doubles)
	{
		std::println("  {:<38}{:>19}  {:<15}{:>19}", "Largest |GPU - CPU| coefficient", std::format("{:.1e}", floats), "", std::format("{:.1e}", doubles));
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A section of the basis table, the 1 / h array or the span lookup: the title and the five rows they share.
	void printBuildRows(std::string_view title, BuildTimes const& f, BuildTimes const& d)
	{
		printSectionHeader(title);
		printComparison("Rebuild, computation only", f.rebuildCompute, d.rebuildCompute);
		printComparison("Rebuild, incl. copies CPU <-> GPU", f.rebuildWithCopies, d.rebuildWithCopies);
		printComparison("Build once, computation only", f.buildOnceCompute, d.buildOnceCompute);
		printComparison("Build once, incl. copies CPU <-> GPU", f.buildOnceWithCopies, d.buildOnceWithCopies);
		printComparison("First build in this program", f.firstBuild, d.firstBuild);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printCpuVsGpuHeader(int degree, std::size_t numKnots)
	{
		cudaDeviceProp properties{};
		gpu::checkCuda(cudaGetDeviceProperties(&properties, 0));
		std::size_t const numSpans = numKnots - 2 * static_cast<std::size_t>(degree) - 1;
		std::println();
		std::println("Table builds on the CPU (1 thread) vs the GPU ({}, sm_{}{})", properties.name, properties.major, properties.minor);
		std::println("  {} spans, degree {}. Times in µs: best of at least {} runs and {} s (first build: GPU one run, CPU as in build once).", withThousands(numSpans), degree, kRuns, kMinSeconds);
		std::println("  Rebuild    = memory allocated beforehand and reused (e.g. a table rebuilt whenever the curve changes).");
		std::println("  Build once = the build allocates its own memory (CPU: constructor, or buildInverseSpanLengths; GPU: cudaMalloc,\n"
		             "               and new host vectors incl. copies), and frees its temporaries (GPU incl. copies: all device buffers); the result is kept.");
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printBasisSection(BasisTableTimes const& f, BasisTableTimes const& d)
	{
		printBuildRows("BASIS TABLE  (knots -> basis table)", f.rows, d.rows);
		printDifferences(f.difference, d.difference);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printInverseSpanLengthsSection(InverseSpanLengthTimes const& f, InverseSpanLengthTimes const& d)
	{
		printBuildRows("1 / H ARRAY  (knots -> 1 / h; one array per knot vector, shared by all its tables)", f.rows, d.rows);
		std::println("  {:<38}{:>19}  {:<15}{:>19}", "Values that differ from the CPU", f.differingValues, "", d.differingValues);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printSpanLookupSection(SpanLookupTimes const& f, SpanLookupTimes const& d)
	{
		printBuildRows("SPAN LOOKUP  (knots -> lookup table, 2 cells per span)", f.rows, d.rows);
		std::println("  {:<38}{:>19}  {:<15}{:>19}", "Cells that differ from the CPU", f.differingCells, "", d.differingCells);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printCurveSections(CurveTableTimes const& f, CurveTableTimes const& d)
	{
		printSectionHeader("CURVE TABLE, STAGE 2 ONLY  (basis table -> curve table; basis table already built)");
		printComparison("Build once, computation only", f.stage2BuildOnceCompute, d.stage2BuildOnceCompute);
		printSectionHeader("CURVE TABLE, WHOLE JOB  (knots + control points -> basis table -> curve table)");
		printComparison("Build once, incl. copies CPU <-> GPU", f.buildOnceWithCopies, d.buildOnceWithCopies);
		printComparison("First build in this program", f.firstBuild, d.firstBuild);
		printDifferences(f.difference, d.difference);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void printCpuVsGpuLegend()
	{
		std::println();
		std::println("What the GPU column includes:");
		std::println("  computation only   the kernel(s) on data already on the GPU. Rebuild: CUDA events around the launch;");
		std::println("                     build once: host clock until the GPU is done, incl. cudaMalloc of the result");
		std::println("  incl. copies       upload the inputs, the kernel(s), download the result into CPU memory (host clock)");
		std::println("  First build        build once incl. copies, the first time: the program's first CUDA call also starts");
		std::println("                     CUDA (float basis table, ~0.2 s), every other first build loads its kernel");
		std::println("The 1 / h array is measured only in its own section here; the precomputation below includes it.");
	}
}  // namespace

/*---------------------------------------------------------------------------------------------------------------------------------------------*/

namespace bench
{
	// Measures everything before printing: asking for the device name is a CUDA call too, and would
	// create the context before float's first call.
	void compareTableBuilds(int degree, std::size_t numKnots)
	{
		BasisTableTimes const floats = measureBasisTable<float>(degree, numKnots);
		BasisTableTimes const doubles = measureBasisTable<double>(degree, numKnots);
		CurveTableTimes const curveFloats = measureCurveTable<float>(degree, numKnots);
		CurveTableTimes const curveDoubles = measureCurveTable<double>(degree, numKnots);
		InverseSpanLengthTimes const invHFloats = measureInverseSpanLengths<float>(degree, numKnots);
		InverseSpanLengthTimes const invHDoubles = measureInverseSpanLengths<double>(degree, numKnots);
		SpanLookupTimes const lookupFloats = measureSpanLookup<float>(degree, numKnots);
		SpanLookupTimes const lookupDoubles = measureSpanLookup<double>(degree, numKnots);
		printCpuVsGpuHeader(degree, numKnots);
		printBasisSection(floats, doubles);
		printCurveSections(curveFloats, curveDoubles);
		printInverseSpanLengthsSection(invHFloats, invHDoubles);
		printSpanLookupSection(lookupFloats, lookupDoubles);
		printCpuVsGpuLegend();
	}
}  // namespace bench
