#pragma once

#include <charconv>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

/// Converts a text to a positive integer.
/// @param text only digits, e.g. "16"
/// @return the number, at least 1
/// @throws std::invalid_argument if text contains anything else or if the number does not fit
///         in an int
inline int parse_positive(const std::string &text) {
    int value = 0;
    const char* end = text.data() + text.size();
    const std::from_chars_result result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc() || result.ptr != end || value < 1) {
        throw std::invalid_argument("'" + text + "' is not a positive integer");
    }
    return value;
}

// The options of a program, written on the command line as --name value.
class Options {
  public:
    /// Reads the arguments of main.
    /// An error stops the program, so that a typo cannot silently change a measurement.
    /// @param argc number of arguments, as in main
    /// @param argv the arguments, as in main: the first is the name of the program
    /// @param defaults name, without "--", and default value of each option that the program
    ///        accepts
    /// @throws std::invalid_argument for an unknown or repeated option and for one without a value
    Options(const int argc, const char* const* argv,
            const std::map<std::string, std::string> &defaults)
        : values(defaults) {
        for (int i = 1; i < argc; i += 2) {
            const std::string option = argv[i];
            if (option.rfind("--", 0) != 0 || values.count(option.substr(2)) == 0) {
                throw std::invalid_argument("unknown option '" + option + "'");
            }
            const std::string value = i + 1 < argc ? argv[i + 1] : "";
            if (value.empty() || value.rfind("--", 0) == 0) {
                throw std::invalid_argument("missing value for '" + option + "'");
            }
            if (!given.insert(option.substr(2)).second) {
                throw std::invalid_argument("'" + option + "' is given twice");
            }
            values[option.substr(2)] = value;
        }
    }

    /// Looks up an option.
    /// @param name name of the option, without "--"
    /// @return its value as text: the one given on the command line, or the default
    /// @throws std::out_of_range if name is not among the defaults, a mistake in the program
    std::string text(const std::string &name) const { return values.at(name); }

    /// Looks up an option that must be a positive integer.
    /// @param name name of the option, without "--"
    /// @return its value as a number
    /// @throws std::invalid_argument if the value is not a positive integer
    /// @throws std::out_of_range if name is not among the defaults, a mistake in the program
    int integer(const std::string &name) const { return parse_positive(text(name)); }

    /// Refuses the options that would have no effect, so that the user cannot think that they had.
    /// @param names names of the options, without "--"
    /// @param reason when they have no effect, e.g. "with --data"
    /// @throws std::invalid_argument if one of them is on the command line
    void refuse(const std::vector<std::string> &names, const std::string &reason) const {
        for (const std::string &name: names) {
            if (given.count(name) > 0)
                throw std::invalid_argument("'--" + name + "' has no effect " + reason);
        }
    }

  private:
    std::map<std::string, std::string> values;
    std::set<std::string> given; // names of the options on the command line
};
