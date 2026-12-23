// ============================================================
//  matrix_rain.cpp  -  terminal "digital rain" animation
//  Build: g++ -std=c++17 -O2 -o matrix_rain matrix_rain.cpp
//  Run:   ./matrix_rain      (Ctrl-C to quit)
// ============================================================

#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <thread>
#include <csignal>
#include <cstdlib>
#include <sys/ioctl.h>
#include <unistd.h>

// ------------------------------------------------------------
//  ANSI escape helpers
// ------------------------------------------------------------
namespace ansi {

const std::string CLEAR_SCREEN = "\033[2J";
const std::string CURSOR_HOME  = "\033[H";
const std::string HIDE_CURSOR  = "\033[?25l";
const std::string SHOW_CURSOR  = "\033[?25h";
const std::string RESET        = "\033[0m";

// Four shades of green, darkest tail to brightest head.
const std::string TAIL_GREEN   = "\033[38;5;22m";
const std::string DIM_GREEN    = "\033[38;5;28m";
const std::string MID_GREEN    = "\033[38;5;40m";
const std::string BRIGHT_GREEN = "\033[38;5;46m";
const std::string HEAD_WHITE   = "\033[38;5;231m";

inline std::string moveTo(int row, int col) {
    return "\033[" + std::to_string(row) + ";" + std::to_string(col) + "H";
}

} // namespace ansi

// ------------------------------------------------------------
//  The glyph set: katakana, digits, and a few symbols
// ------------------------------------------------------------
static const std::vector<std::string> GLYPHS = {
    "ア", "イ", "ウ", "エ", "オ",
    "カ", "キ", "ク", "ケ", "コ",
    "サ", "シ", "ス", "セ", "ソ",
    "タ", "チ", "ツ", "テ", "ト",
    "ナ", "ニ", "ヌ", "ネ", "ノ",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ":", ".", "=", "*", "+", "-", "<", ">"
};

// ------------------------------------------------------------
//  Random number plumbing
// ------------------------------------------------------------
static std::mt19937& rng() {
    static std::mt19937 engine{
        static_cast<unsigned>(
            std::chrono::steady_clock::now().time_since_epoch().count())
    };
    return engine;
}

static int randInt(int lo, int hi) {
    std::uniform_int_distribution<int> dist(lo, hi);
    return dist(rng());
}

static const std::string& randGlyph() {
    return GLYPHS[randInt(0, static_cast<int>(GLYPHS.size()) - 1)];
}

// ------------------------------------------------------------
//  Terminal geometry
// ------------------------------------------------------------
struct Size {
    int rows = 24;
    int cols = 80;
};

static Size terminalSize() {
    Size s;
    struct winsize w{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_row > 0) {
        s.rows = w.ws_row;
        s.cols = w.ws_col;
    }
    return s;
}

// ------------------------------------------------------------
//  One falling column of glyphs
// ------------------------------------------------------------
class Column {
public:
    explicit Column(int rows) : rows_(rows) {
        respawn(true);
    }

    // Send the column back to the top with fresh parameters.
    void respawn(bool stagger = false) {
        length_ = randInt(4, std::max(6, rows_ / 2));
        speed_  = randInt(1, 3);
        tick_   = 0;
        head_   = stagger ? -randInt(0, rows_) : -length_;
    }

    // Advance the head; respawn once the tail clears the bottom.
    void advance() {
        if (++tick_ < speed_) return;
        tick_ = 0;
        ++head_;
        if (head_ - length_ > rows_) respawn();
    }

    int  head()   const { return head_; }
    int  length() const { return length_; }

private:
    int rows_   = 0;
    int head_   = 0;
    int length_ = 0;
    int speed_  = 1;
    int tick_   = 0;
};

// ------------------------------------------------------------
//  The animation itself
// ------------------------------------------------------------
class MatrixRain {
public:
    MatrixRain() {
        resize();
    }

    // Rebuild the column list to match the current terminal.
    void resize() {
        Size s = terminalSize();
        rows_ = s.rows;
        cols_ = s.cols;
        columns_.clear();
        columns_.reserve(cols_);
        for (int c = 0; c < cols_; ++c)
            columns_.emplace_back(rows_);
    }

    // Pick a colour based on how far a cell sits behind the head.
    static const std::string& shadeFor(int depth, int length) {
        if (depth == 0)            return ansi::HEAD_WHITE;
        if (depth == 1)            return ansi::BRIGHT_GREEN;
        if (depth < length / 3)    return ansi::MID_GREEN;
        if (depth < 2 * length / 3) return ansi::DIM_GREEN;
        return ansi::TAIL_GREEN;
    }

    // Compose one frame into a single string, then write it once.
    std::string renderFrame() const {
        std::string frame;
        frame.reserve(static_cast<size_t>(rows_) * cols_ * 8);
        frame += ansi::CLEAR_SCREEN;
        frame += ansi::CURSOR_HOME;

        for (int c = 0; c < cols_; ++c) {
            const Column& col = columns_[static_cast<size_t>(c)];
            for (int d = 0; d < col.length(); ++d) {
                int row = col.head() - d;
                if (row < 0 || row >= rows_) continue;
                frame += ansi::moveTo(row + 1, c + 1);
                frame += shadeFor(d, col.length());
                frame += randGlyph();
            }
        }

        frame += ansi::RESET;
        return frame;
    }

    // Step every column forward one tick.
    void update() {
        for (Column& col : columns_)
            col.advance();
    }

    void drawFrame() const {
        std::string frame = renderFrame();
        std::cout.write(frame.data(),
                        static_cast<std::streamsize>(frame.size()));
        std::cout.flush();
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }

private:
    int rows_ = 0;
    int cols_ = 0;
    std::vector<Column> columns_;
};

// ------------------------------------------------------------
//  Clean shutdown on Ctrl-C
// ------------------------------------------------------------
static volatile std::sig_atomic_t g_running = 1;

static void handleSignal(int) {
    g_running = 0;
}

static void restoreTerminal() {
    std::cout << ansi::RESET
              << ansi::SHOW_CURSOR
              << ansi::CLEAR_SCREEN
              << ansi::CURSOR_HOME;
    std::cout.flush();
}

// ------------------------------------------------------------
//  Entry point
// ------------------------------------------------------------
int main() {
    std::signal(SIGINT,  handleSignal);
    std::signal(SIGTERM, handleSignal);

    std::ios::sync_with_stdio(false);
    std::cout << ansi::HIDE_CURSOR << ansi::CLEAR_SCREEN;
    std::cout.flush();

    MatrixRain rain;
    const auto frameDelay = std::chrono::milliseconds(60);

    int sinceResizeCheck = 0;

    while (g_running) {
        rain.drawFrame();
        rain.update();

        // Re-measure the terminal every couple of seconds.
        if (++sinceResizeCheck > 30) {
            sinceResizeCheck = 0;
            Size now = terminalSize();
            if (now.rows != rain.rows() || now.cols != rain.cols())
                rain.resize();
        }

        std::this_thread::sleep_for(frameDelay);
    }

    restoreTerminal();
    return 0;
}
