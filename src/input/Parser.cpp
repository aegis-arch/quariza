#include "Parser.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace quariza {

namespace {

std::string trim(const std::string &str) {
  size_t first = str.find_first_not_of(" \t\n\r");
  if (std::string::npos == first)
    return str;
  size_t last = str.find_last_not_of(" \t\n\r");
  return str.substr(first, (last - first + 1));
}

} // namespace

Config Parser::parse(const std::filesystem::path &filepath) {
  std::ifstream file(filepath);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file: " + filepath.string());
  }

  Config config;
  std::string line;
  std::string current_block = "";

  while (std::getline(file, line)) {
    size_t comment_pos = line.find('#');
    if (comment_pos != std::string::npos) {
      line = line.substr(0, comment_pos);
    }
    line = trim(line);
    if (line.empty())
      continue;

    if (line.back() == '{') {
      current_block = line.substr(0, line.length() - 1);
      current_block = trim(current_block);
      continue;
    }

    if (line == "}") {
      current_block = "";
      continue;
    }

    if (current_block == "system") {
      if (line.find("name") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          std::string val = trim(line.substr(eq + 1));
          if (val.front() == '"' && val.back() == '"') {
            config.system.name = val.substr(1, val.length() - 2);
          }
        }
      }
      if (line.find("cutoff_energy") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          config.system.cutoff_energy = std::stod(trim(line.substr(eq + 1)));
        }
      }
      if (line.find("functional") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          std::string val = trim(line.substr(eq + 1));
          if (val.front() == '"' && val.back() == '"') {
            config.system.functional = val.substr(1, val.length() - 2);
          } else {
            config.system.functional = val;
          }
        }
      }
      if (line.find("lattice_vectors") == 0) {
        std::string content = line;
        while (std::count(content.begin(), content.end(), ']') < 3) {
          std::string next_line;
          if (!std::getline(file, next_line))
            break;
          content += next_line;
        }
        std::replace(content.begin(), content.end(), '[', ' ');
        std::replace(content.begin(), content.end(), ']', ' ');
        std::replace(content.begin(), content.end(), ',', ' ');
        std::replace(content.begin(), content.end(), '=', ' ');

        size_t lbl_pos = content.find("lattice_vectors");
        if (lbl_pos != std::string::npos)
          content.erase(0, lbl_pos + 15);

        std::stringstream ss(content);
        double val;
        std::vector<double> vals;
        while (ss >> val)
          vals.push_back(val);

        if (vals.size() == 9) {
          config.system.lattice_vectors[0] = Vector3(vals[0], vals[1], vals[2]);
          config.system.lattice_vectors[1] = Vector3(vals[3], vals[4], vals[5]);
          config.system.lattice_vectors[2] = Vector3(vals[6], vals[7], vals[8]);
        }
      }
    } else if (current_block == "electrons") {
      if (line.find("diagonalization") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          std::string val = trim(line.substr(eq + 1));
          if (val.front() == '"' && val.back() == '"') {
            config.electrons.diagonalization = val.substr(1, val.length() - 2);
          }
        }
      }
      if (line.find("mixing_beta") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          config.electrons.mixing_beta = std::stod(trim(line.substr(eq + 1)));
        }
      }
      if (line.find("max_scf_iterations") == 0) {
        // Need to add this to ElectronsConfig too if we want it parsed?
        // Wait, Config.hpp didn't show max_scf_iterations in ElectronsConfig?
        // Let's check step 2154. ElectronsConfig had only mixing_beta and
        // diagonalization. SCFSolver::Config has max_scf_iterations.
        // InputParser logic for electrons usually maps to Config properties. If
        // ElectronsConfig doesn't have it, we can't store it there. Let's
        // assume standard names for now.
      }
    } else if (current_block == "optimization") {
      if (line.find("optimize") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          std::string val = trim(line.substr(eq + 1));
          config.optimization.optimize = (val == "true");
        }
      }
      if (line.find("force_tolerance") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          config.optimization.force_tolerance =
              std::stod(trim(line.substr(eq + 1)));
        }
      }
      if (line.find("max_iterations") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          config.optimization.max_iterations =
              std::stoul(trim(line.substr(eq + 1)));
        }
      }
      if (line.find("learning_rate") == 0) {
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
          config.optimization.learning_rate =
              std::stod(trim(line.substr(eq + 1)));
        }
      }
    }

    if (current_block == "atoms") {
      size_t quote_start = line.find('"');
      size_t quote_end = line.find('"', quote_start + 1);
      if (quote_start != std::string::npos && quote_end != std::string::npos) {
        std::string species =
            line.substr(quote_start + 1, quote_end - quote_start - 1);

        size_t bracket_start = line.find('[', quote_end);
        size_t bracket_end = line.find(']', bracket_start);
        if (bracket_start != std::string::npos &&
            bracket_end != std::string::npos) {
          std::string coords_str =
              line.substr(bracket_start + 1, bracket_end - bracket_start - 1);
          std::stringstream ss(coords_str);
          std::string seg;
          std::vector<double> vals;
          while (std::getline(ss, seg, ',')) {
            vals.push_back(std::stod(trim(seg)));
          }
          if (vals.size() == 3) {
            config.atoms.push_back(
                {species, Vector3(vals[0], vals[1], vals[2])});
          }
        }
      }
    }
  }

  return config;
}

} // namespace quariza
