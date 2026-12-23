#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "common/csv.hpp"

// Returns the lines of a file.
std::vector<std::string> read_lines(const std::string &path) {
    std::ifstream file(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        lines.push_back(line);
    }
    return lines;
}

// Returns the cells of a CSV line, including the empty ones.
std::vector<std::string> split(const std::string &line) {
    std::vector<std::string> cells(1);
    for (const char c: line) {
        if (c == ',') {
            cells.emplace_back();
        } else {
            cells.back() += c;
        }
    }
    return cells;
}

// Returns the cell of a column in a line, looking the column up in the header.
std::string cell(const std::vector<std::string> &lines, const int line, const std::string &column) {
    const std::vector<std::string> names = split(lines.at(0));
    const std::vector<std::string> cells = split(lines.at(line));
    const auto position = std::find(names.begin(), names.end(), column) - names.begin();
    return cells.at(position);
}

// Returns true if the writer refuses the row.
bool is_rejected(CsvWriter &writer, const CsvRow &row) {
    try {
        writer.write(row);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// Returns true if the file cannot be used by a writer.
bool cannot_open(const std::string &path) {
    try {
        CsvWriter writer(path);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

int main() {
    // The files are written in the working folder, different for each build.
    const std::string path = "test_csv.csv";
    const std::string other = "test_csv_other.csv";
    // A run stopped halfway can leave the files, one of them read-only.
    chmod(other.c_str(), S_IRUSR | S_IWUSR);
    std::remove(path.c_str());
    std::remove(other.c_str());

    // Numbers are written with all the digits needed to read them back.
    CHECK(to_text(0.3) == "0.3");
    CHECK(std::stod(to_text(1.0 / 3.0)) == 1.0 / 3.0);
    CHECK(std::stod(to_text(12.000000123)) == 12.000000123);
    CHECK(std::stod(to_text(2.5e-8)) == 2.5e-8);

    const std::string header =
        "exp,variant,problem,operation,n_or_size,classes,batch,k,shape,nt,p_req,p_actual,"
        "schedule_req,schedule_eff,wait_policy,spin,chunk,block,layout,order,build,compiler,"
        "dataset,seed,rep,wall_s,cpu_s,t_thread_max_s,t_thread_mean_s,t_serial_s,kept,diff,"
        "extra,missing,jaccard,precision,recall,ap,timestamp";
    const std::vector<std::string> automatic = {"build", "compiler", "wait_policy", "spin",
                                                "timestamp"};

    // One row with a different value in every column that the caller fills. It
    // is read while the writer is still open, so the writer must have flushed it.
    setenv("OMP_WAIT_POLICY", "passive", 1);
    setenv(SPIN_VARIABLE, "17", 1);
    CsvRow full;
    for (const std::string &column: CSV_COLUMNS) {
        if (std::find(automatic.begin(), automatic.end(), column) == automatic.end()) {
            full[column] = column + "_value";
        }
    }
    {
        CsvWriter writer(path);
        writer.write(full);
        const std::vector<std::string> lines = read_lines(path);
        CHECK(lines.size() == 2);
        if (lines.size() != 2) return check_status();
        CHECK(lines[0] == header);
        CHECK(split(lines[1]).size() == split(header).size());
        for (const auto &[column, value]: full) {
            CHECK(cell(lines, 1, column) == value);
        }
        CHECK(cell(lines, 1, "build") == BUILD_NAME);
        CHECK(cell(lines, 1, "compiler") == COMPILER_NAME);
        CHECK(cell(lines, 1, "wait_policy") == "passive");
        CHECK(cell(lines, 1, "spin") == "17");
        const std::string timestamp = cell(lines, 1, "timestamp");
        CHECK(timestamp.size() == 20 && timestamp.substr(0, 2) == "20");
        CHECK(timestamp.size() == 20 && timestamp[10] == 'T' && timestamp[19] == 'Z');
    }

    // A second writer adds rows and no second header. The columns that are not
    // set stay empty, and unset variables are written as "default".
    unsetenv("OMP_WAIT_POLICY");
    unsetenv(SPIN_VARIABLE);
    {
        CsvWriter writer(path);
        writer.write({{"exp", "X1"}, {"wall_s", to_text(0.25)}});
        const std::vector<std::string> lines = read_lines(path);
        CHECK(lines.size() == 3);
        if (lines.size() != 3) return check_status();
        CHECK(cell(lines, 2, "exp") == "X1");
        CHECK(cell(lines, 2, "wall_s") == "0.25");
        CHECK(cell(lines, 2, "diff") == "");
        CHECK(cell(lines, 2, "t_thread_max_s") == "");
        CHECK(cell(lines, 2, "wait_policy") == "default");
        CHECK(cell(lines, 2, "spin") == "default");

        // Rejected rows are not written.
        CHECK(is_rejected(writer, {{"wal_s", "1"}}));
        for (const std::string &column: automatic) {
            CHECK(is_rejected(writer, {{column, "vec"}}));
        }
        CHECK(is_rejected(writer, {{"dataset", "a,b"}}));
        CHECK(is_rejected(writer, {{"dataset", "a\"b"}}));
        CHECK(is_rejected(writer, {{"dataset", "a\nb"}}));
        CHECK(read_lines(path).size() == 3);
    }

    // A file with other columns is left as it is.
    {
        std::ofstream old_file(other);
        old_file << "exp,wall_s\n";
    }
    CHECK(cannot_open(other));
    CHECK(read_lines(other).size() == 1);

    // An empty file gets the header.
    {
        std::ofstream empty_file(other);
    }
    CHECK(!cannot_open(other));
    CHECK(read_lines(other) == std::vector<std::string>{header});

    CHECK(cannot_open("missing_folder/results.csv"));

    // A file that cannot be written is refused at once, not at the first row,
    // which comes after a measurement. The root user can write every file.
    chmod(other.c_str(), S_IRUSR);
    if (geteuid() != 0) CHECK(cannot_open(other));

    // A failed write must not be silent. With the largest file size set to 0,
    // writing fails like on a full disk.
    {
        CsvWriter writer(path);
        std::signal(SIGXFSZ, SIG_IGN); // otherwise the system stops the program
        rlimit limit;
        getrlimit(RLIMIT_FSIZE, &limit);
        const rlim_t previous = limit.rlim_cur;
        limit.rlim_cur = 0;
        setrlimit(RLIMIT_FSIZE, &limit);
        bool failed = false;
        try {
            writer.write({{"exp", "X1"}});
        } catch (const std::runtime_error &) {
            failed = true;
        }
        limit.rlim_cur = previous;
        setrlimit(RLIMIT_FSIZE, &limit);
        CHECK(failed);
    }

    chmod(other.c_str(), S_IRUSR | S_IWUSR);
    std::remove(path.c_str());
    std::remove(other.c_str());
    return check_status();
}
