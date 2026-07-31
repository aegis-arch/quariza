#include "UpfReader.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace quariza {

namespace {

std::string get_attribute(const std::string &tag_line,
                          const std::string &attr) {
  size_t pos = tag_line.find(attr + "=\"");
  if (pos == std::string::npos)
    return "";
  size_t start = pos + attr.length() + 2;
  size_t end = tag_line.find("\"", start);
  return tag_line.substr(start, end - start);
}

} // namespace

Pseudopotential UpfReader::read(const std::filesystem::path &filepath) {
  std::ifstream file(filepath);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open UPF file: " + filepath.string());
  }

  Pseudopotential pp;
  std::string line;

  // Very naive XML parser for UPF v2
  bool in_mesh = false;
  bool in_header = false;

  while (std::getline(file, line)) {
    // Strip whitespace
    line.erase(0, line.find_first_not_of(" \t\r\n"));

    if (line.find("<PP_HEADER") == 0) {
      in_header = true;
    }

    if (in_header) {
      std::string z_val_str = get_attribute(line, "z_valence");
      if (!z_val_str.empty())
        pp.z_valence = std::stod(z_val_str);

      std::string elem = get_attribute(line, "element");
      if (!elem.empty())
        pp.element = elem;

      // Parse functional (e.g., " SLA  PW   PBE  PBE" means PBE)
      std::string func = get_attribute(line, "functional");
      if (!func.empty()) {
        // QE functional format: "SLA PW PBE PBE" or "SLA PZ" for LDA
        if (func.find("PBE") != std::string::npos) {
          pp.functional = "PBE";
        } else if (func.find("PZ") != std::string::npos ||
                   func.find("LDA") != std::string::npos) {
          pp.functional = "LDA";
        } else {
          pp.functional = "LDA"; // Default fallback
        }
      }

      if (line.find("/>") != std::string::npos ||
          line.find(">") != std::string::npos) {
        // If this is the start line <PP_HEADER ...>, check if it also ends
        // here. Or if it's a subsequent line ending with /> or > But strict UPF
        // v2 might look like <PP_HEADER> ... </PP_HEADER> ? Actually usually it
        // is <PP_HEADER attr="..." /> My mock is <PP_HEADER ... /> split over
        // lines.

        // To be safe: if we found opening <PP_HEADER, we are in header.
        // If we see />, we are done.
        if (line.find("/>") != std::string::npos) {
          in_header = false;
        }
        // If we see > but not /> it might be start of block, but PP_HEADER is
        // usually self-closing or empty content. Let's assume for now it closes
        // with /> or we see </PP_HEADER>
        if (line.find("</PP_HEADER>") != std::string::npos) {
          in_header = false;
        }
      }
    }

    if (line.find("<PP_MESH") == 0) {
      in_mesh = true;
      continue;
    }
    if (line.find("</PP_MESH>") == 0) {
      in_mesh = false;
    }

    if (in_mesh && !line.empty() && line[0] != '<') {
      // Expecting columns: r, rab, (mesh_size inferred)
      // UPF format varies, usually <PP_R> ... </PP_R> inside MESH
    }

    // Let's look for specific sub-tags inside MESH or top level in older
    // formats
    if (line.find("<PP_R>") == 0) {
      // Read R
      while (std::getline(file, line) &&
             line.find("</PP_R>") == std::string::npos) {
        std::stringstream ss(line);
        double val;
        while (ss >> val)
          pp.r.push_back(val);
      }
    }
    if (line.find("<PP_RAB>") == 0) {
      while (std::getline(file, line) &&
             line.find("</PP_RAB>") == std::string::npos) {
        std::stringstream ss(line);
        double val;
        while (ss >> val)
          pp.rab.push_back(val);
      }
    }
    if (line.find("<PP_LOCAL>") == 0) {
      while (std::getline(file, line) &&
             line.find("</PP_LOCAL>") == std::string::npos) {
        std::stringstream ss(line);
        double val;
        while (ss >> val)
          pp.v_loc.push_back(val);
      }
    }

    // Parse Non-Local Projectors
    if (line.find("<PP_NONLOCAL>") == 0) {
      while (std::getline(file, line) &&
             line.find("</PP_NONLOCAL>") == std::string::npos) {

        // Parse PP_BETA.N blocks
        if (line.find("<PP_BETA.") != std::string::npos) {
          BetaProjector beta;
          beta.index = pp.betas.size();

          // Extract angular momentum from attribute
          std::string l_str = get_attribute(line, "angular_momentum");
          beta.l = l_str.empty() ? 0 : std::stoi(l_str);

          // Read beta values until closing tag
          while (std::getline(file, line) &&
                 line.find("</PP_BETA") == std::string::npos) {
            std::stringstream ss(line);
            double val;
            while (ss >> val)
              beta.beta_r.push_back(val);
          }

          pp.betas.push_back(beta);
        }

        // Parse PP_DIJ (coupling matrix)
        if (line.find("<PP_DIJ>") == 0) {
          std::vector<Real> dij_flat;
          while (std::getline(file, line) &&
                 line.find("</PP_DIJ>") == std::string::npos) {
            std::stringstream ss(line);
            double val;
            while (ss >> val)
              dij_flat.push_back(val);
          }

          // Convert flat array to matrix (assuming diagonal or dense)
          int n = pp.betas.size();
          pp.D_ij.resize(n, std::vector<Real>(n, 0.0));
          size_t k = 0;
          for (int i = 0; i < n && k < dij_flat.size(); ++i) {
            for (int j = 0; j < n && k < dij_flat.size(); ++j) {
              pp.D_ij[i][j] = dij_flat[k++];
            }
          }
        }
      }
      pp.num_projectors = pp.betas.size();
    }
  }

  pp.mesh_size = pp.r.size();

  return pp;
}

} // namespace quariza
