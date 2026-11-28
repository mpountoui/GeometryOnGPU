#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <numbers>
#include <string_view>
#include <vector>

#include "geom/newton_raphson.hpp"
#include "geom/nurbs_curve.hpp"
#include "viz/newton_plot.hpp"
#include "viz/svg_document.hpp"

#ifdef GEOM_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace
{
#ifdef GEOM_HAS_CUDA
	// Returns false (after printing the error) if a CUDA call failed.
	bool checkCuda(cudaError_t err)
	{
		if (err == cudaSuccess)
		{
			return true;
		}
		std::cerr << "CUDA error: " << cudaGetErrorString(err) << '\n';
		return false;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	bool printCudaDevice(int index)
	{
		cudaDeviceProp prop{};
		if (!checkCuda(cudaGetDeviceProperties(&prop, index)))
		{
			return false;
		}
		std::cout << "CUDA device " << index << ": " << prop.name << " (sm_" << prop.major << prop.minor << ")\n";
		return true;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	bool printCudaDevices()
	{
		int deviceCount = 0;
		if (!checkCuda(cudaGetDeviceCount(&deviceCount)))
		{
			return false;
		}
		for (int i = 0; i < deviceCount; ++i)
		{
			if (!printCudaDevice(i))
			{
				return false;
			}
		}
		if (deviceCount == 0)
		{
			std::cout << "No CUDA devices found\n";
		}
		return true;
	}
#else
	bool printCudaDevices()
	{
		std::cout << "Built without CUDA\n";
		return true;
	}
#endif
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	using Curve  = geom::NurbsCurve<double>;
	using Points = std::vector<geom::Point3<double>>;
	using Values = std::vector<double>;
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The rational cubic of Figure 4.1 (The NURBS Book, p.119), with made-up control points.
	Curve figure41Curve()
	{
		Points const points{{0, 0, 0}, {1, 2, 0}, {3, 3, 0}, {4, 0, 0}, {6, 0, 0}, {7, 2, 0}, {9, 2, 0}};
		return Curve(3, {0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1}, points, Values{1, 1, 1, 3, 1, 1, 1});
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// The quadratic of Ex4.1 (p.122) with weight w_1 changed, as in Figure 4.4.
	Curve example41Curve(double w1)
	{
		Points const points{{0, 0, 0}, {1, 1, 0}, {3, 2, 0}, {4, 1, 0}, {5, -1, 0}};
		return Curve(2, {0, 0, 0, 1, 2, 3, 3, 3}, points, Values{1, w1, 1, 1, 1});
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A quarter of the unit circle as a rational quadratic Bezier (book Chapter 7).
	Curve quarterCircle()
	{
		Points const points{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
		return Curve(2, {0, 0, 0, 1, 1, 1}, points, Values{1, std::numbers::sqrt2 / 2, 1});
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void writeSingleCurve(std::filesystem::path const& path, Curve const& curve)
	{
		viz::SvgDocument svg(800, 600);
		viz::addNurbsCurve(svg, curve, "#1f6feb", true);
		svg.save(path);
		std::cout << "wrote " << path.string() << '\n';
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Figure 4.4: one control polygon, w_1 = 0.3 (green), 1 (blue) and 4 (purple).
	void writeWeightComparison(std::filesystem::path const& path)
	{
		viz::SvgDocument svg(800, 600);
		viz::addNurbsCurve(svg, example41Curve(0.3), "#2da44e", true);
		viz::addNurbsCurve(svg, example41Curve(1.0), "#1f6feb", false);
		viz::addNurbsCurve(svg, example41Curve(4.0), "#8250df", false);
		svg.save(path);
		std::cout << "wrote " << path.string() << '\n';
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// A Newton-Raphson plot for f(x) = 0 from x0, drawn on [a, b].
	template <typename F, typename DF>
	void writeNewtonPlot(std::filesystem::path const& path, F f, DF df, double x0, double a, double b)
	{
		viz::SvgDocument svg(800, 600);
		geom::NewtonResult<double> const result = viz::addNewtonPlot(svg, f, df, x0, a, b);
		svg.save(path);
		std::cout << "wrote " << path.string() << std::format("  (root {:.12g} after {} steps)", result.root, result.iterations) << '\n';
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	void writeDemoSvgs(std::filesystem::path const& directory)
	{
		std::filesystem::create_directories(directory);
		writeSingleCurve(directory / "figure41.svg", figure41Curve());
		writeSingleCurve(directory / "quarter_circle.svg", quarterCircle());
		writeWeightComparison(directory / "weights.svg");
		// Newton's own example x^3 - 2x - 5 = 0, and x^2 - 2 = 0 (sqrt 2), both from x0 = 3.
		writeNewtonPlot(directory / "newton_cubic.svg", [](double x) { return x * x * x - 2.0 * x - 5.0; }, [](double x) { return 3.0 * x * x - 2.0; }, 3.0, 1.5, 3.2);
		writeNewtonPlot(directory / "newton_sqrt2.svg", [](double x) { return x * x - 2.0; }, [](double x) { return 2.0 * x; }, 3.0, 0.0, 3.2);
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Writes the demo SVGs to directory.
	int runSvgDemo(std::filesystem::path const& directory)
	{
		try
		{
			writeDemoSvgs(directory);
			return 0;
		}
		catch (std::exception const& error)
		{
			std::cerr << "error: " << error.what() << '\n';
			return 1;
		}
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	struct Options
	{
		bool writeSvg{false};
		std::filesystem::path svgDirectory{};   // empty: an "svg" folder next to the executable
		bool valid{true};
	};
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Handles argv[i] if it is a flag: --svg, or --svg-dir DIR / --svg-dir=DIR (which also turn on --svg; the first
	// form consumes DIR, so it advances i). Returns false for anything else, a missing DIR included.
	bool parseFlag(int argc, char* argv[], int& i, Options& options)
	{
		std::string_view const arg = argv[i];
		std::string_view const dirFlag = "--svg-dir";
		if (arg == dirFlag && i + 1 < argc)
		{
			options.svgDirectory = argv[++i];
		}
		else if (arg.size() > dirFlag.size() + 1 && arg.starts_with(dirFlag) && arg[dirFlag.size()] == '=')
		{
			options.svgDirectory = arg.substr(dirFlag.size() + 1);
		}
		else if (arg != "--svg")
		{
			return false;
		}
		options.writeSvg = true;
		return true;
	}
	
/*---------------------------------------------------------------------------------------------------------------------------------------------*/
	
	// Named flags only, in any order; any other argument makes the options invalid.
	Options parseOptions(int argc, char* argv[])
	{
		Options options{};
		for (int i = 1; i < argc && options.valid; ++i)
		{
			options.valid = parseFlag(argc, argv, i, options);
		}
		if (options.svgDirectory.empty())
		{
			options.svgDirectory = std::filesystem::path(argv[0]).parent_path() / "svg";
		}
		return options;
	}
}  // namespace

/*---------------------------------------------------------------------------------------------------------------------------------------------*/

// geometry_on_gpu [--svg] [--svg-dir DIR]: lists the CUDA devices, or with --svg writes the demo SVGs to an "svg"
// folder next to the executable (--svg-dir DIR, or --svg-dir=DIR, writes them to DIR instead).
int main(int argc, char* argv[])
{
	Options const options = parseOptions(argc, argv);
	if (!options.valid)
	{
		std::cerr << "usage: geometry_on_gpu [--svg] [--svg-dir DIR]\n";
		return 1;
	}
	std::cout << "GeometryOnGPU\n";
	if (options.writeSvg)
	{
		return runSvgDemo(options.svgDirectory);
	}
	return printCudaDevices() ? 0 : 1;
}
