#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "common/cli.hpp"

/// Reads some words as the arguments that follow the name of a program.
/// @param words the arguments
/// @return the options, with threads, reps and csv as accepted names
/// @throws std::invalid_argument if Options refuses the words
Options read_options(std::vector<const char*> words) {
    const std::map<std::string, std::string> defaults = {
        {"threads", "4"}, {"reps", "10"}, {"csv", "results.csv"}};
    words.insert(words.begin(), "program");
    return Options(static_cast<int>(words.size()), words.data(), defaults);
}

/// Checks that wrong arguments are refused.
/// @param words the arguments that follow the name of the program
/// @return true if Options refuses them
bool is_rejected(const std::vector<const char*> &words) {
    try {
        read_options(words);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

/// Checks that a wrong number is refused.
/// @param text the number as text
/// @return true if parse_positive refuses it
bool is_not_positive(const std::string &text) {
    try {
        parse_positive(text);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

/// Checks the reading of the options and of the positive integers.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Without arguments every option has its default.
    const Options none = read_options({});
    CHECK(none.integer("threads") == 4);
    CHECK(none.integer("reps") == 10);
    CHECK(none.text("csv") == "results.csv");

    // The given values replace the defaults, in any order.
    const Options given = read_options({"--csv", "x.csv", "--threads", "32"});
    CHECK(given.integer("threads") == 32);
    CHECK(given.integer("reps") == 10);
    CHECK(given.text("csv") == "x.csv");

    CHECK(is_rejected({"--thread", "8"}));                // unknown option
    CHECK(is_rejected({"xxthreads", "8"}));               // without --
    CHECK(is_rejected({"--threads=8"}));                  // only --name value
    CHECK(is_rejected({"8"}));                            // a word alone
    CHECK(is_rejected({"--threads"}));                    // no value at the end
    CHECK(is_rejected({"--csv", "--reps"}));              // an option is no value
    CHECK(is_rejected({"--csv", ""}));                    // empty value
    CHECK(is_rejected({"--reps", "5", "--reps", "6"}));   // given twice
    CHECK(is_rejected({"--reps", "5", "--extra", "1"}));  // the last pair is read

    // refuse() looks at the names on the command line, not at the values: 10 is also the default.
    const Options ten = read_options({"--reps", "10"});
    ten.refuse({"threads", "csv"}, "here");
    bool refused = false;
    try {
        ten.refuse({"threads", "reps"}, "here");
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused);

    // An option that the program did not declare is an error of the program.
    bool undeclared = false;
    try {
        none.text("thread");
    } catch (const std::out_of_range &) {
        undeclared = true;
    }
    CHECK(undeclared);

    // integer() checks the whole value: it does not read "10x" as 10.
    bool not_an_integer = false;
    try {
        read_options({"--reps", "10x"}).integer("reps");
    } catch (const std::invalid_argument &) {
        not_an_integer = true;
    }
    CHECK(not_an_integer);

    CHECK(parse_positive("1") == 1);
    CHECK(parse_positive("100000") == 100000);
    CHECK(parse_positive("2147483647") == 2147483647);
    const std::vector<std::string> wrong = {"", "0", "-4", "+4", "8x",
                                            "x8", " 8", "8 ", "1.5", "2147483648"};
    for (const std::string &text: wrong) {
        CHECK(is_not_positive(text));
    }

    return check_status();
}
