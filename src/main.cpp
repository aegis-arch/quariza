#include "algo/GeometryOptimizer.hpp"
#include "dft/Functional.hpp"
#include "dft/PlaneWaveHamiltonian.hpp"
#include "dft/SCFSolver.hpp"
#include "input/Parser.hpp"
#include "input/UpfReader.hpp"
#include "math/FFT.hpp"
#include "math/LOBPCG.hpp"
#include "physics/PlaneWaveBasis.hpp"
#include <cstdlib> // for rand
#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <vector>

using Real =
    double; // Or use quariza::Real if accessible, but double is fine for main.

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "Usage: quariza <input_file>" << std::endl;
    return 1;
  }

  try {
    std::string filename = argv[1];
    if (filename.find(".upf") != std::string::npos ||
        filename.find(".UPF") != std::string::npos) {
      auto pp = quariza::UpfReader::read(filename);
      std::cout << "Parsed UPF for Element: " << pp.element << std::endl;
      std::cout << "Z Valence: " << pp.z_valence << std::endl;
      std::cout << "Mesh Size: " << pp.mesh_size << std::endl;
      if (!pp.r.empty())
        std::cout << "R[0]: " << pp.r[0] << std::endl;
    } else {
      auto config = quariza::Parser::parse(argv[1]);
      std::cout << "Successfully parsed: " << config.system.name << std::endl;
      std::cout << "Cutoff: " << config.system.cutoff_energy << " Ry"
                << std::endl;

      // Load Pseudos
      std::vector<quariza::Pseudopotential> pseudos;

      // Try to load UPF files for each unique species
      std::set<std::string> species_set;
      for (const auto &atom : config.atoms) {
        species_set.insert(atom.species);
      }

      std::filesystem::path input_dir =
          std::filesystem::path(argv[1]).parent_path();
      if (input_dir.empty())
        input_dir = ".";

      for (const auto &species : species_set) {
        // Try to find UPF file: species.upf or species.UPF
        std::filesystem::path upf_path = input_dir / (species + ".upf");
        if (!std::filesystem::exists(upf_path)) {
          upf_path = input_dir / (species + ".UPF");
        }

        if (std::filesystem::exists(upf_path)) {
          auto pp = quariza::UpfReader::read(upf_path);
          pseudos.push_back(pp);
          std::cout << "Loaded pseudopotential for " << species
                    << " (Z=" << pp.z_valence
                    << ", projectors=" << pp.num_projectors << ")" << std::endl;
        } else {
          // Create mock pseudopotential
          quariza::Pseudopotential pp;
          pp.element = species;
          pp.z_valence = 4.0; // Default
          pp.mesh_size = 100;
          for (int i = 0; i < 100; ++i) {
            pp.r.push_back(0.01 * (i + 1));
            pp.rab.push_back(0.01);
            pp.v_loc.push_back(-pp.z_valence / (0.01 * (i + 1)));
          }
          pseudos.push_back(pp);
          std::cout << "Using mock pseudopotential for " << species
                    << std::endl;
        }
      }

      // Test Basis
      quariza::physics::PlaneWaveBasis basis(config.system.lattice_vectors,
                                             config.system.cutoff_energy);
      std::cout << "Basis Size (Num G-vectors): " << basis.num_pw()
                << std::endl;
      auto grid = basis.fft_grid_size();
      std::cout << "FFT Grid: " << grid[0] << "x" << grid[1] << "x" << grid[2]
                << std::endl;

      // Select exchange-correlation functional
      // Priority: 1) Input file setting, 2) First pseudopotential's functional,
      // 3) LDA
      std::unique_ptr<quariza::ExchangeCorrelation> xc_ptr;
      std::string func_name = config.system.functional;

      // If using default (LDA) and PP has a functional, use PP's
      if (func_name == "LDA" && !pseudos.empty() &&
          !pseudos[0].functional.empty()) {
        func_name = pseudos[0].functional;
        std::cout << "Auto-detected XC functional from PP: " << func_name
                  << std::endl;
      } else {
        std::cout << "Using XC functional: " << func_name << std::endl;
      }

      if (func_name == "Quarizon") {
        xc_ptr = std::make_unique<quariza::Quarizon>();
      } else if (func_name == "Quariza4") {

        xc_ptr = std::make_unique<quariza::Quariza4>();
      } else if (func_name == "Quariza3r" || func_name == "Quariza3R") {
        xc_ptr = std::make_unique<quariza::Quariza3r>();
      } else if (func_name == "Quariza2") {

        xc_ptr = std::make_unique<quariza::Quariza2>();
      } else if (func_name == "Quariza1") {
        xc_ptr = std::make_unique<quariza::Quariza1>();
      } else if (func_name == "r2SCAN" || func_name == "R2SCAN") {
        xc_ptr = std::make_unique<quariza::r2SCAN>();
      } else if (func_name == "SCAN") {
        xc_ptr = std::make_unique<quariza::SCAN>();
      } else if (func_name == "PBE") {
        xc_ptr = std::make_unique<quariza::PBE>();
      } else {
        // Default to LDA
        xc_ptr = std::make_unique<quariza::LDA>();
      }

      quariza::PlaneWaveHamiltonian H(basis, pseudos, config.atoms, *xc_ptr);

      std::cout << "Hamiltonian Initialized." << std::endl;

      // Initialize Random Wavefunctions
      // We need 2 * num_pw real numbers per band (Real/Imag parts interspersed)
      size_t num_pw = basis.num_pw();
      size_t buffer_size = 2 * num_pw;

      size_t num_bands = 4; // Let's solve for 4 bands
      std::vector<std::vector<Real>> wavefunctions(
          num_bands, std::vector<Real>(buffer_size));

      // Randomize
      for (auto &wf : wavefunctions) {
        for (auto &val : wf) {
          val = (Real)rand() / RAND_MAX - 0.5;
        }
      }

      // Solve
      std::vector<Real> eigenvalues;
      quariza::SCFSolver::Config scf_config;
      scf_config.max_scf_iterations = 20;
      scf_config.scf_tolerance = 1e-5;
      scf_config.mixing_beta = 0.4;
      scf_config.lobpcg_config.max_iterations =
          20; // Fewer inner iterations per SCF step

      std::cout << "Starting SCF Calculation..." << std::endl;

      // 6. Geometry Optimization or Single Point
      bool optimize_geometry = config.optimization.optimize;

      // Make atoms mutable for geometry optimization
      std::vector<quariza::AtomConfig> atoms = config.atoms;

      if (optimize_geometry) {
        std::cout << "Starting Geometry Optimization (Steepest Descent)"
                  << std::endl;
        std::cout << "Tolerance: " << config.optimization.force_tolerance
                  << " Ha/Bohr" << std::endl;

        quariza::GeometryOptimizer::Params opt_params;
        opt_params.max_iterations = config.optimization.max_iterations;
        opt_params.force_tolerance = config.optimization.force_tolerance;
        opt_params.learning_rate = config.optimization.learning_rate;

        quariza::GeometryOptimizer optimizer(opt_params);

        // Capture necessary variables by reference or value
        auto energy_force_calc =
            [&](const std::vector<quariza::AtomConfig> &current_atoms)
            -> std::pair<quariza::Real, quariza::Forces> {
          // Re-build Hamiltonian with new positions
          // Note: Basis and Pseudos are constant
          quariza::PlaneWaveHamiltonian H_opt(basis, pseudos, current_atoms,
                                              *xc_ptr);

          // Run SCF
          // We can restart from previous wavefunctions?
          // Ideally yes, but here we restart random/fresh for safety or pass
          // previous? "wavefunctions" variable in main scope can be used as
          // input guess? Yes, let's reuse 'wavefunctions' as initial guess if
          // dimensions match.

          quariza::SCFSolver solver(H_opt);
          // solver.set_config(scf_config); // set_config removed from
          // SCFSolver? Actually SCFSolver::solve takes config.

          // Use the 'eigenvalues' vector from the main scope to store results
          solver.solve(wavefunctions, eigenvalues, scf_config);

          // Calculate Forces
          quariza::Forces forces = H_opt.calculate_forces(wavefunctions);

          quariza::Real total_energy = solver.get_total_energy();
          return {total_energy, forces};
        };

        optimizer.optimize(atoms, energy_force_calc);

      } else {
        // Original Single Point calc
        quariza::PlaneWaveHamiltonian H(basis, pseudos, atoms, *xc_ptr);
        quariza::SCFSolver scf_solver(H);
        scf_solver.solve(wavefunctions, eigenvalues, scf_config);
      }

      // 7. Output Final Results
      std::cout << "Final Atomic Positions:" << std::endl;
      for (const auto &atom : atoms) {
        std::cout << atom.species << " " << atom.position << std::endl;
      }

      std::cout
          << "Eigenvalues (Hartree? Ry?): "
          << std::endl; // H is typically in Ry in PW codes if 0.5 G^2 used.
      // But if we used -0.5 Laplacian = 0.5 G^2, that is Hartree atomic units.
      // If we used G^2 only for Rydberg.
      // In PlaneWaveHamiltonian: "Real kin = 0.5 * g.q2;" -> This suggests
      // Hartree units (if q is in atomic units). Check Basis: q2 = |G|^2. If G
      // is in Bohr^-1, then 0.5*G^2 is Hartree.
      for (auto e : eigenvalues) {
        std::cout << "  " << e << std::endl;
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
