#pragma once

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

namespace quariza {

// Log levels
enum class LogLevel { DEBUG = 0, INFO = 1, WARN = 2, ERROR = 3, NONE = 4 };

class Logger {
public:
  static Logger &instance() {
    static Logger logger;
    return logger;
  }

  void set_level(LogLevel level) { level_ = level; }
  void set_output_file(const std::string &path) {
    std::lock_guard<std::mutex> lock(mutex_);
    file_.open(path);
    use_file_ = file_.is_open();
  }

  void log(LogLevel level, const std::string &msg) {
    if (level < level_)
      return;

    std::lock_guard<std::mutex> lock(mutex_);
    std::string prefix = get_prefix(level);

    if (use_file_ && file_.is_open()) {
      file_ << prefix << msg << std::endl;
    }

    // Also print to console for INFO and above
    if (level >= LogLevel::INFO) {
      std::cout << prefix << msg << std::endl;
    }
  }

  // Convenience methods
  void debug(const std::string &msg) { log(LogLevel::DEBUG, msg); }
  void info(const std::string &msg) { log(LogLevel::INFO, msg); }
  void warn(const std::string &msg) { log(LogLevel::WARN, msg); }
  void error(const std::string &msg) { log(LogLevel::ERROR, msg); }

  // Stream-style logging
  template <typename T> void info(const std::string &label, const T &value) {
    std::ostringstream oss;
    oss << label << ": " << value;
    info(oss.str());
  }

private:
  Logger() : level_(LogLevel::INFO), use_file_(false) {}
  ~Logger() {
    if (file_.is_open())
      file_.close();
  }

  std::string get_prefix(LogLevel level) {
    switch (level) {
    case LogLevel::DEBUG:
      return "[DEBUG] ";
    case LogLevel::INFO:
      return "[INFO]  ";
    case LogLevel::WARN:
      return "[WARN]  ";
    case LogLevel::ERROR:
      return "[ERROR] ";
    default:
      return "";
    }
  }

  LogLevel level_;
  bool use_file_;
  std::ofstream file_;
  std::mutex mutex_;
};

// Macros for convenient logging
#define LOG_DEBUG(msg) quariza::Logger::instance().debug(msg)
#define LOG_INFO(msg) quariza::Logger::instance().info(msg)
#define LOG_WARN(msg) quariza::Logger::instance().warn(msg)
#define LOG_ERROR(msg) quariza::Logger::instance().error(msg)

} // namespace quariza
