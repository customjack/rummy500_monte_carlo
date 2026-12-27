#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <random>
#include <thread>
#include <unordered_map>
namespace py = pybind11;
using namespace std;
using Mask = uint64_t;
using Pair = array<int, 2>;
using Hands = array<Mask, 2>;
using Action = tuple<int, Mask, int>;
using Event = pair<int, Action>;
enum Kind { Stock, Pickup, Meld, Lay, Discard };
constexpr Mask bit(int i) { return Mask(1) << i; }
constexpr Mask deck = bit(52) - 1;
int take(Mask &m) {
  int i = countr_zero(m);
  m &= m - 1;
  return i;
}
struct Tables {
  Mask rank[13]{}, suit[4]{}, links[52]{};
  int value[52]{};
  vector<Mask> triples[52], starts[52];
  unordered_map<Mask, Mask> extend;
  void add(Mask m, Mask ends) {
    extend[m] |= ends;
    starts[countr_zero(m)].push_back(m);
    if (popcount(m) == 3)
      for (Mask x = m; x;) {
        int i = take(x);
        triples[i].push_back(m);
        links[i] |= m ^ bit(i);
      }
  }
  Tables() {
    for (int i = 0; i < 52; i++) {
      rank[i % 13] |= bit(i);
      suit[i / 13] |= bit(i);
      value[i] = i % 13 == 0 ? 15 : i % 13 >= 9 ? 10 : 5;
    }
    for (auto r : rank) {
      add(r, 0);
      for (Mask x = r; x;) {
        auto b = bit(take(x));
        add(r ^ b, b);
      }
    }
    for (int s = 0; s < 52; s += 13)
      for (int l = 0; l <= 11; l++) {
        Mask m = 0;
        for (int h = l; h <= 13 && h - l < 13; h++) {
          m |= bit(s + h % 13);
          if (h - l < 2 || (l == 1 && h == 13))
            continue;
          add(m, ((l ? bit(s + l - 1) : 0) |
                  (h < 13 ? bit(s + (h + 1) % 13) : 0)) &
                     ~m);
        }
      }
  }
} const T;
int points(Mask m) {
  if (m & ~deck)
    throw invalid_argument("invalid mask");
  int v = 0;
  while (m)
    v += T.value[take(m)];
  return v;
}
bool low(Mask m) {
  return (m & T.rank[0]) && (m & T.rank[1]) && !(m & T.rank[12]);
}
struct Rules {
  int hand = 7, target = 500, bonus = 0;
  bool continue_empty = true, force_empty = true, force_top = true,
       force_deep = true, both = true, final_discard = true,
       immediate_empty = false, ties = false, return_top = false;
  void check() const {
    if (hand < 1 || hand > 25 || target < 1)
      throw invalid_argument("invalid hand size or target");
  }
  int winner(Pair score) const {
    if (max(score[0], score[1]) < target)
      return -1;
    if (score[0] == score[1])
      return ties ? 2 : -1;
    return score[1] > score[0];
  }
};
struct Public {
  Rules rules;
  int p = 0, n = 0, turns = 0, out = -1;
  bool draw = true, done = false;
  Mask must = 0, blocked = 0;
  Hands known{}, played{};
  Pair count{}, score{}, total{}, pickups{};
  vector<int> pile;
  vector<pair<Mask, int>> board;
  vector<Event> history;
};
struct View : Public {
  Mask hand = 0;
};
struct State : Public {
  Hands hands{};
  vector<int> stock;
  State() = default;
  State(uint64_t seed, Rules r, int first, Pair scores) {
    r.check();
    if (first < 0 || first > 1)
      throw invalid_argument("bad seat");
    rules = r;
    p = first;
    total = scores;
    stock.resize(52);
    iota(stock.begin(), stock.end(), 0);
    shuffle(stock.begin(), stock.end(), mt19937_64(seed));
    for (int i = 0; i < 2 * r.hand; i++) {
      hands[i % 2] |= bit(stock.back());
      stock.pop_back();
    }
    pile.push_back(stock.back());
    stock.pop_back();
    n = stock.size();
    count = {r.hand, r.hand};
  }
  View view() const { return View{*this, hands[p]}; }
  Pair result() const {
    Pair r = score;
    for (int i : {0, 1})
      r[i] += (out == i ? rules.bonus : 0) - points(hands[i]);
    return r;
  }
  void apply(Action a, bool record = true);
};
State sample(const View &v, uint64_t seed) {
  State s;
  static_cast<Public &>(s) = v;
  int q = 1 - v.p;
  s.hands[v.p] = v.hand;
  s.hands[q] = v.known[q];
  Mask pool = deck & ~(v.hand | v.known[q] | v.played[0] | v.played[1]);
  for (int i : v.pile)
    pool &= ~bit(i);
  while (pool)
    s.stock.push_back(take(pool));
  shuffle(s.stock.begin(), s.stock.end(), mt19937_64(seed));
  while (int(s.stock.size()) > s.n) {
    s.hands[q] |= bit(s.stock.back());
    s.stock.pop_back();
  }
  return s;
}
// Callback may stop after the first witness for a compulsory pickup.
template <class Emit>
bool plays(const Public &v, Mask h, Mask required, Emit emit) {
  for (Mask x = h; x;) {
    int c = take(x);
    for (auto m : T.starts[c]) {
      if ((m & h) != m || (required && !(m & required)) ||
          (v.rules.final_discard && m == h))
        continue;
      if (emit(Action{Meld, m, 0}))
        return true;
      if (popcount(m) == 13 && emit(Action{Meld, m, 1}))
        return true;
    }
  }
  if (!v.rules.final_discard || popcount(h) > 1)
    for (int j = 0; j < int(v.board.size()); j++) {
      auto [m, o] = v.board[j];
      if (o != v.p && !v.rules.both)
        continue;
      Mask x = T.extend.at(m) & h & (required ? required : deck);
      while (x) {
        Mask b = bit(take(x));
        if (emit(Action{Lay, b, j}))
          return true;
        if (popcount(m) == 12 && !(m & T.rank[0]) &&
            emit(Action{Lay, b, j + 16}))
          return true;
      }
    }
  return false;
}
vector<Action> legal(const Public &v, Mask h) {
  vector<Action> a;
  if (v.done)
    return a;
  if (v.draw) {
    if (v.n)
      a.emplace_back(Stock, 0, 0);
    Mask pile = 0;
    for (int d = 1; d <= int(v.pile.size()); d++) {
      Mask b = bit(v.pile[v.pile.size() - d]);
      pile |= b;
      if (!(d == 1 ? (v.rules.force_top || (!v.n && v.rules.force_empty))
                   : v.rules.force_deep) ||
          plays(v, h | pile, b, [](Action) { return true; }))
        a.emplace_back(Pickup, pile, d);
    }
  } else {
    plays(v, h, v.must, [&](Action x) {
      if (!v.blocked || (h ^ get<1>(x)) != v.blocked)
        a.push_back(x);
      return false;
    });
    if (!v.must)
      for (Mask x = h & ~v.blocked; x;)
        a.emplace_back(Discard, bit(take(x)), 0);
  }
  return a;
}
int gain(const Public &v, Action a) {
  auto [k, m, j] = a;
  if (k == Meld)
    return points(m) - 10 * (low(m) || (popcount(m) == 13 && !j));
  if (k == Lay)
    return points(m) -
           10 * bool((m & T.rank[0]) && (v.board[j % 16].first & T.rank[1]) &&
                     (j >= 16 || !(v.board[j % 16].first & T.rank[12])));
  return 0;
}
void State::apply(Action a, bool record) {
  auto [k, m, j] = a;
  if (record)
    history.emplace_back(p, a);
  auto &h = hands[p];
  if (draw) {
    draw = false;
    turns++;
    if (k == Stock) {
      h |= bit(stock.back());
      stock.pop_back();
      if (--n == 0 && rules.immediate_empty)
        done = true;
    } else {
      pickups[p]++;
      h |= m;
      known[p] |= m;
      Mask b = bit(pile[pile.size() - j]);
      pile.resize(pile.size() - j);
      if (j == 1 ? (rules.force_top || (!n && rules.force_empty))
                 : rules.force_deep)
        must = b;
      if (j == 1 && !rules.return_top)
        blocked = b;
    }
  } else {
    h ^= m;
    known[p] &= ~m;
    must = 0;
    if (k == Discard)
      pile.push_back(countr_zero(m));
    else {
      score[p] += gain(*this, a);
      played[p] |= m;
      if (k == Meld)
        board.emplace_back(m, p);
      else
        board[j % 16].first |= m;
    }
    if (!h) {
      done = true;
      out = p;
    } else if (k == Discard) {
      blocked = 0;
      draw = true;
      if (!n && !rules.continue_empty)
        done = true;
    }
  }
  count[p] = popcount(h);
  if (draw && !done) {
    p = 1 - p;
    if (!n && legal(*this, hands[p]).empty())
      done = true;
  }
}
using Weights = array<double, 16>;
Weights features(const Public &v, Mask hand, Action a) {
  auto [k, m, j] = a;
  int p = v.p, q = 1 - p;
  bool buy = k == Pickup, play = k == Meld || k == Lay;
  Mask h = buy ? hand | m : hand & ~m;
  Mask unavailable = v.played[0] | v.played[1] | v.known[q];
  for (int c : v.pile)
    unavailable |= bit(c);
  unavailable &= ~h;
  if (!buy)
    unavailable |= m;
  double future = 0, outs = 0, links = 0, complete = 0, risk = 0, dead = 0,
         high = 0;
  double time = min(1., min(v.n / 14., v.count[q] / 5.));
  for (Mask x = h; x;) {
    int c = take(x);
    int live = 0;
    for (auto t : T.triples[c]) {
      if (t & unavailable)
        continue;
      live++;
      int missing = popcount(t & ~h);
      double val = points(t) - (low(t) ? 10 : 0);
      if (!missing)
        complete += val / 3;
      else if (missing == 1) {
        outs += .5;
        future += val * .5 * time;
      } else
        future += val * .035 * time * time;
    }
    links += max(0, live - 1);
    if (!live)
      dead++;
    if (T.value[c] >= 10)
      high += time;
  }
  if (k == Discard) {
    for (auto t : T.triples[countr_zero(m)])
      if (!(t & (h | v.played[0] | v.played[1])))
        risk += .15 + popcount(t & v.known[q]);
    for (auto [b, o] : v.board)
      if ((o == q || v.rules.both) && (T.extend.at(b) & m))
        risk += 3;
    risk *= 1. + double(v.pickups[q]) / max(1, v.turns);
  }
  double exposure = 0;
  if (play && v.rules.both) {
    Mask ends = T.extend.at(k == Meld ? m : m | v.board[j % 16].first) &
                ~(h | v.played[0] | v.played[1]);
    exposure = popcount(ends) + 2 * popcount(ends & v.known[q]);
  }
  double delta = play           ? points(m) + gain(v, a)
                 : k == Discard ? points(m)
                 : k == Stock   ? -8
                                : -points(m);
  int residual = popcount(h) + (k == Stock);
  if (buy) {
    int best = 0;
    Mask b = bit(v.pile[v.pile.size() - j]);
    plays(v, h, b, [&](Action x) {
      residual = min(residual, popcount(h ^ get<1>(x)));
      best = max(best, points(get<1>(x)) + gain(v, x));
      return false;
    });
    delta += best;
    // Discourage a free pickup with no immediate scoring opportunity.
    if (!best)
      delta -= 12;
  }
  double urgency = 1 - time;
  double lead =
      clamp(double(v.total[p] - v.total[q] + v.score[p] - v.score[q]) /
                v.rules.target,
            -1., 1.);
  double proximity =
      clamp(double(max(v.total[p] + v.score[p], v.total[q] + v.score[q])) /
                v.rules.target,
            0., 1.);
  return {delta / 20.,
          -points(h) / 50.,
          future / 50.,
          outs / 5.,
          links / 20.,
          double(!residual || ((buy || play) && residual == 1)) *
              (1 + v.count[q] / 10.),
          -exposure / 3.,
          -risk / 3.,
          buy ? j * time / 5. : 0.,
          -dead / 5.,
          high / 5.,
          complete / 50.,
          -residual / 10.,
          -urgency * points(h) / 50.,
          play ? gain(v, a) / 20. : 0.,
          (lead + proximity) * (play ? 1. : 0.)};
}
Action choose(const Public &v, Mask hand, const vector<Action> &a,
              const vector<double> &w, mt19937_64 &rng) {
  if (a.empty())
    throw logic_error("no legal actions");
  if (w.empty())
    return a[rng() % a.size()];
  if (w.size() != 16)
    throw invalid_argument("expected 16 weights");
  double best = -1e100;
  Action result = a.front();
  for (auto x : a) {
    auto f = features(v, hand, x);
    double z = inner_product(f.begin(), f.end(), w.begin(), 0.);
    // Break repeated exchanges in heuristic play.
    if (!v.rules.force_top && get<0>(x) == Stock &&
        v.turns > 2 * (51 - 2 * v.rules.hand - v.n) + 8)
      z += 10000;
    if (z > best) {
      best = z;
      result = x;
    }
  }
  return result;
}
using Clock = chrono::steady_clock;
struct Stats {
  Pair went{}, liability{}, depth{}, buys{}, decisions{};
  array<double, 2> seconds{};
  int turns = 0, rounds = 0, empty = 0;
};
void finish(State &s, const vector<double> &a, const vector<double> &b,
            mt19937_64 &rng, Stats &t) {
  while (!s.done) {
    if (s.turns > 5000)
      throw runtime_error("nonterminating round");
    auto start = Clock::now();
    int p = s.p;
    auto x = choose(s, s.hands[p], legal(s, s.hands[p]), p ? b : a, rng);
    t.seconds[p] += chrono::duration<double>(Clock::now() - start).count();
    t.decisions[p]++;
    if (get<0>(x) == Pickup) {
      t.depth[p] += get<2>(x);
      t.buys[p]++;
    }
    s.apply(x, false);
  }
  t.rounds++;
  t.turns += s.turns;
  if (s.out >= 0)
    t.went[s.out]++;
  else
    t.empty++;
  for (int i : {0, 1})
    t.liability[i] += points(s.hands[i]);
}
using Policies = array<vector<double>, 2>;
auto match(uint64_t seed, Rules rules, const Policies &w) {
  Stats t;
  Pair total{};
  int winner = -1;
  mt19937_64 rng(seed);
  while (winner < 0) {
    if (t.rounds >= 2000)
      throw runtime_error("match exceeded 2000 rounds");
    State s(seed + t.rounds, rules, t.rounds % 2, total);
    finish(s, w[0], w[1], rng, t);
    auto diff = s.result();
    for (int i : {0, 1})
      total[i] += diff[i];
    winner = rules.winner(total);
  }
  return make_tuple(winner, total, t.rounds, t.turns, t.empty, t.went,
                    t.liability, t.depth, t.buys, t.seconds, t.decisions);
}
auto batch(vector<uint64_t> seeds, Rules rules, const Policies &w,
           int threads) {
  vector<decltype(match(0, rules, w))> results(seeds.size());
  atomic<size_t> index = 0;
  vector<exception_ptr> errors(seeds.size());
  vector<jthread> workers;
  for (int i = 0; i < min(max(1, threads), int(seeds.size())); i++)
    workers.emplace_back([&] {
      while (true) {
        size_t j = index++;
        if (j >= seeds.size())
          break;
        try {
          results[j] = match(seeds[j], rules, w);
        } catch (...) {
          errors[j] = current_exception();
        }
      }
    });
  workers.clear();
  for (auto e : errors)
    if (e)
      rethrow_exception(e);
  return results;
}
// Time native kernels separately from Python dispatch and data conversion.
auto benchmark(int n) {
  if (n < 1)
    throw invalid_argument("positive iteration count required");
  State s(0, Rules{}, 0, {});
  mt19937_64 rng(1);
  size_t checksum = 0;
  double detect = 0, generate = 0, step = 0;
  for (int i = 0; i < n; i++) {
    if (s.done)
      s = State(rng(), Rules{}, 0, {});
    Mask h = s.hands[s.p];
    auto start = Clock::now();
    plays(s, h, 0, [&](Action) {
      checksum++;
      return false;
    });
    auto mid = Clock::now();
    auto actions = legal(s, h);
    auto end = Clock::now();
    auto a = actions[rng() % actions.size()];
    auto before = Clock::now();
    s.apply(a, false);
    auto after = Clock::now();
    detect += chrono::duration<double>(mid - start).count();
    generate += chrono::duration<double>(end - mid).count();
    step += chrono::duration<double>(after - before).count();
  }
  return make_tuple(n / detect, n / generate, n / step, checksum);
}
PYBIND11_MODULE(native, m) {
  m.def("benchmark", &benchmark);
  py::class_<Rules>(m, "Rules")
      .def(py::init<>())
      .def_readwrite("hand", &Rules::hand)
      .def_readwrite("target", &Rules::target)
      .def_readwrite("bonus", &Rules::bonus)
      .def_readwrite("force_top", &Rules::force_top)
      .def_readwrite("force_deep", &Rules::force_deep)
      .def_readwrite("both", &Rules::both)
      .def_readwrite("final_discard", &Rules::final_discard)
      .def_readwrite("immediate_empty", &Rules::immediate_empty)
      .def_readwrite("force_empty", &Rules::force_empty)
      .def_readwrite("continue_empty", &Rules::continue_empty)
      .def_readwrite("ties", &Rules::ties)
      .def_readwrite("return_top", &Rules::return_top)
      .def("winner", &Rules::winner);
  py::class_<Public>(m, "Public")
      .def_readonly("p", &Public::p)
      .def_readonly("n", &Public::n)
      .def_readonly("turns", &Public::turns)
      .def_readonly("out", &Public::out)
      .def_readonly("draw", &Public::draw)
      .def_readonly("done", &Public::done)
      .def_readonly("must", &Public::must)
      .def_readonly("blocked", &Public::blocked)
      .def_readonly("known", &Public::known)
      .def_readonly("played", &Public::played)
      .def_readonly("count", &Public::count)
      .def_readonly("score", &Public::score)
      .def_readonly("total", &Public::total)
      .def_readonly("pickups", &Public::pickups)
      .def_readonly("pile", &Public::pile)
      .def_readonly("board", &Public::board)
      .def_readonly("history", &Public::history)
      .def_property_readonly("rules", [](const Public &v) { return v.rules; });
  py::class_<View, Public>(m, "View")
      .def_readonly("hand", &View::hand)
      .def("legal", [](const View &v) { return legal(v, v.hand); })
      .def("sample", &::sample)
      .def("features",
           [](const View &v) {
             vector<Weights> fs;
             for (auto a : legal(v, v.hand))
               fs.push_back(features(v, v.hand, a));
             return fs;
           })
      .def("choose", [](const View &v, vector<double> w, uint64_t seed) {
        mt19937_64 rng(seed);
        return choose(v, v.hand, legal(v, v.hand), w, rng);
      });
  py::class_<State, Public>(m, "State")
      .def(py::init<uint64_t, Rules, int, Pair>(), py::arg("seed"),
           py::arg("rules") = Rules{}, py::arg("first") = 0,
           py::arg("scores") = Pair{})
      .def("view", &State::view)
      .def("result", &State::result)
      .def("audit", [](const State &s) { return make_pair(s.hands, s.stock); })
      .def("step",
           [](State &s, Action a) {
             auto acts = legal(s, s.hands[s.p]);
             if (find(acts.begin(), acts.end(), a) == acts.end())
               throw invalid_argument("illegal action");
             s.apply(a);
           })
      .def(
          "finish",
          [](State &s, Policies w, uint64_t seed) {
            Stats t;
            mt19937_64 rng(seed);
            finish(s, w[0], w[1], rng, t);
            return s.result();
          },
          py::call_guard<py::gil_scoped_release>());
  m.def("batch", &batch, py::call_guard<py::gil_scoped_release>());
  m.def("points", &points);
  m.def("melds", [](Mask h) {
    if (h & ~deck)
      throw invalid_argument("invalid mask");
    vector<Mask> ms;
    while (h) {
      Mask all = h;
      int c = take(h);
      for (auto b : T.starts[c])
        if ((all & b) == b)
          ms.push_back(b);
    }
    return ms;
  });
}
