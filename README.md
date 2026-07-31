# Quariza

**A Modern Plane-Wave DFT Code Written in C++**

Quariza is a high-performance density functional theory (DFT) implementation using plane-wave basis sets and pseudopotentials. It features a custom SCF solver, support for multiple exchange-correlation functionals including novel research functionals, atomic forces, geometry optimization, and native UPF v2.0 pseudopotential parsing.

---

## ✅ Implemented Features

### Core DFT Engine
- **Plane-Wave Basis**: Automatic G-vector generation with energy cutoff
- **Pseudopotentials**: UPF v2.0 format reader (norm-conserving, ultrasoft)
- **Hamiltonian**:
  - Kinetic energy operator (reciprocal space)
  - Local potential from pseudopotential
  - Non-local potential (Kleinman-Bylander projectors, l=0,1,2,3)
- **SCF Solver**: Block LOBPCG eigensolver with density mixing
- **FFT Integration**: FFTW3-based 3D transforms

### Exchange-Correlation Functionals
| Rung | Functional | Status | Description |
|------|------------|--------|-------------|
| LDA | PZ81 | ✅ Stable | Perdew-Zunger '81 |
| GGA | PBE | ✅ Stable | Perdew-Burke-Ernzerhof |
| Meta-GGA | SCAN | ✅ Stable | Sun et al. 2015 |
| Meta-GGA | r2SCAN | ✅ Stable | Regularized SCAN (Furness 2020) |
| Meta-GGA | Quariza2 | ✅ Stable | Constraint-based custom functional |
| Meta-GGA | Quariza3r | ✅ Stable | Regularized Gen-3 Meta-GGA |
| Meta-GGA | Quariza4 | ✅ Stable | Full PW92, D3 dispersion ready |
| Local Hybrid | Quarizon | ✅ Stable | O(N) hybrid via local mixing |

### Forces & Dynamics (NEW!)
- **Atomic Forces**:
  - ✅ Ewald forces (ion-ion derivatives)
  - ✅ Local forces (Hellmann-Feynman)
  - ✅ Non-local forces (KB projector derivatives)
- **Geometry Optimization**:
  - ✅ `GeometryOptimizer` class (Steepest Descent)
  - ✅ Structure relaxation loop
  - ✅ Force calculation verified and stable

### Input/Output
- Custom `.qza` input format
- Automatic pseudopotential loading from input directory
- Auto-detection of XC functional from UPF file
- Structured logging system

---

## Building

### Requirements

- C++20 compiler (GCC 11+, Clang 14+)
- CMake 3.16+
- FFTW3

### Build Steps

```bash
mkdir build && cd build
cmake ..
cmake --build . -j4
```

The executable will be at `build/bin/quariza`.

---

## Usage

### Single-Point Calculation
```bash
./build/bin/quariza input.qza
```

### Geometry Optimization
Add `optimization` block to your input file:
```
system {
    name = "H2 Molecule"
    cutoff = 20.0
    lattice { ... }
    optimization {
        type = "steepest_descent"
        max_steps = 50
        force_tol = 0.001
    }
}

atoms {
    H  0.0  0.0  0.0
    H  0.0  0.0  1.4
}
```

### Input Format (.qza)

```
system {
    name = "Silicon"
    cutoff = 30.0  # Rydberg
    
    lattice {
        5.43  0.0   0.0
        0.0   5.43  0.0
        0.0   0.0   5.43
    }
}

atoms {
    Si  0.0  0.0  0.0
    Si  2.715  2.715  2.715
}
```

### Pseudopotentials

Place `.upf` files in the same directory as your input file. Quariza will automatically load `{species}.upf` for each atom type.

Recommended sources:
- [Quantum ESPRESSO PseudoDojo](https://www.quantum-espresso.org/pseudopotentials/)
- [SSSP Library](https://www.materialscloud.org/discover/sssp)

---

## Project Structure

```
quariza/
├── src/
│   ├── core/           # Types and logging
│   ├── dft/            # Hamiltonian, SCF, Functionals, Forces
│   ├── input/          # Parser and UPF reader
│   ├── math/           # FFT, LOBPCG, Linear algebra
│   ├── physics/        # Basis, Pseudopotential, Ewald
│   └── main.cpp
├── tests/              # Test input files (h2.qza, hydrogen.qza, si.qza)
└── CMakeLists.txt
```

---

## Example Output

### SCF Calculation
```
Successfully parsed: Silicon
Cutoff: 30 Ry
Loaded pseudopotential for Si (Z=4, projectors=6)
Basis Size (Num G-vectors): 341
FFT Grid: 9x9x9
Hamiltonian Initialized.
Starting SCF Calculation...
[INFO]  SCF Iteration 0
[INFO]    Density Change: 224.618  Eigenvalue[0]: 0.213159
...
```

### Geometry Optimization
```
Starting Geometry Optimization (Steepest Descent)
Tolerance: 0.001 Ha/Bohr
[INFO]  Ewald Energy calculated.
GeoOpt Iter 0: E = -44227.344 Ha, Max Force = 50.009583 Ha/Bohr
[INFO]  SCF Iteration 0
...
GeoOpt Iter 1: E = -44227.501 Ha, Max Force = 32.456782 Ha/Bohr
```

---

## License

MIT License

---

## Author

Part of the **AEGIS** project.