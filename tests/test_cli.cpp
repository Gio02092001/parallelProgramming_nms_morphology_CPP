#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "common/cli.hpp"

// Reads the words as the arguments that follow the name of a program.
Options read_options(std::vector<const char*> words) {
    const std::map<std::string, std::string> defaults = {
        {"threads", "4"}, {"reps", "10"}, {"csv", "results.csv"}};
    words.insert(words.begin(), "program");
    return Options(static_cast<int>(words.size()), words.data(), defaults);
}

// Returns true if the words are refused.
bool is_rejected(const std::vector<const char*> &words) {
    try {
        read_options(words);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// Returns true if parse_positive refuses the text.
bool is_not_positive(const std::string &text) {
    try {
        parse_positive(text);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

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
