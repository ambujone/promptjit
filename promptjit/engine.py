"""The error budget: decides which calls of one prompt group the small model may answer.

Pure rules with no I/O, no clock and no threads. The proxy and the replay tool drive the same code.

A group goes through these phases:
  cold     few calls so far, the big model answers
  waiting  hot, but there is no model that may try
  shadow   the big model answers and the small model is compared with it
  pending  it passed the trial and waits for a person to approve it. The big model answers
  live     the small model answers the calls it is sure about

Too many unsure calls are often chance and not a change. So they only pause the small model: the group is in the shadow phase again and
the big model answers. After PICK new messages, or PAUSE_CALLS calls when they repeat, the model serves again if it is as sure and as
right as before. Else the calls stay back.

"doubt" is about the chance that the small model would have written another answer. A call is sure
when its doubt is at most the threshold. An answer that fails the guard has infinite doubt.
"""
import math

RISK = 0.05          # chance that a model over the limit takes over, for all checks of one model together
PICK = 150           # separate messages used to pick the threshold
CONFIRM = (150, 300, 600, 1200)  # then test it after this many new separate messages
KEEP = 3000          # shadow calls to remember, when most of them are copies
AIM, SURE_AIM = 0.5, 0.3   # the part of the limit that a threshold aims at. The second one passes its trial sooner and needs more held-out calls
MIN_SHARE = 0.2      # a threshold that keeps less than this share of calls is not worth serving
CHECK_RATE = 0.10    # share of local answers compared with the big model
PROVED_RATE = 0.03   # the share once the checks themselves prove that the error is under the limit
FIRST = 300          # calls after a takeover before the checks are spread evenly and the unsure calls count, see passed_on()
FEW, BURST = 5, 20   # local answers to check after a wrong one, and after two wrong ones close together
CLOSE = 6            # two wrong ones are close together within this many checks
CHECK_WAIT = 60      # local answers to wait before the next check after failed checks at most
WINDOW, WINDOW_RISK = 20, 0.003  # move back at more wrong ones in the last 20 checks than a model right at the limit has at this risk
ODDS, ALARM = 3, 7.0       # unsure calls: normal odds against three times the odds, alarm level of the CUSUM
NEW_SHARE, NEW_ALARM = 0.3, 11.0  # answers not given in the trial: the share that the second CUSUM looks for, its alarm level
NEW_RISK = 0.01            # the normal share of such answers is their upper bound at this risk
PAUSE_ODDS = 3 ** 0.5      # after a pause: more unsure calls than these odds against the normal ones are a change, halfway to ODDS
PAUSE_CALLS = 600          # a pause ends after this many compared calls when most of them are copies of the same few messages
RECENT, LOOK_EVERY = 500, 100  # compare the error of the last 500 checks with the limit every 100 checks
POINT_EVERY = 10     # calls between two points of the dashboard's charts


def binom_cdf(k, n, p):
    """P(at most k wrong in n) when each is wrong with chance p, 0 < p < 1."""
    log, total = n * math.log1p(-p), 0.0
    for i in range(min(k, n) + 1):
        total += math.exp(log)
        if i < n:
            log += math.log((n - i) / (i + 1)) + math.log(p) - math.log1p(-p)
    return total


def cusum(score, hit, normal, changed):
    """One step of a CUSUM that looks for a rise in the share of hits from `normal` to `changed`."""
    step = math.log(changed / normal) if hit else math.log((1 - changed) / (1 - normal))
    return max(0.0, score + step)


def upper_bound(k, n, risk):
    """One-sided upper bound on an error rate after k wrong in n (Clopper-Pearson)."""
    if k >= n:
        return 1.0
    low, high = k / n, 1.0
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if binom_cdf(k, n, mid) > risk else (low, mid)
    return high


def too_many(limit):
    """The wrong answers in the last WINDOW checks that move the calls back: 5 for a limit of 5% and 7 for 10%."""
    return next(k for k in range(1, WINDOW + 1) if 1 - binom_cdf(k - 1, WINDOW, limit) < WINDOW_RISK)


class Tally:
    """Wrong answers among checked calls, with near-identical messages counted once.

    samples: (key, wrong) pairs. Messages with the same key are near-identical. Keys in `old` were
    used before, so they are not new proof. The error rate is the larger one of the rate by call and
    the rate by separate message. A common message that is always wrong cannot hide behind rare ones
    and 50 copies of a good one do not count as 50 proofs.
    """

    def __init__(self, samples, old=()):
        by_key = {}
        for key, wrong in samples:
            if key not in old:
                by_key[key] = by_key.get(key, False) or wrong
        self.calls, self.wrong = len(samples), sum(w for _, w in samples)
        self.separate = len(by_key)
        by_message = sum(by_key.values()) / max(1, self.separate)
        self.rate = max(self.wrong / max(1, self.calls), by_message)

    def bound(self, risk=RISK):
        return upper_bound(math.ceil(self.rate * self.separate - 1e-9), self.separate, risk)


class Group:
    """The state of one prompt group. Every attribute is plain data, so vars() can be saved as JSON."""

    def __init__(self, limit=0.05, hot_after=50):
        self.limit, self.hot_after = limit, hot_after
        self.phase, self.epoch = "cold", 0  # the epoch changes with the phase and marks late results
        self.calls = self.local = 0         # all calls, and those the small model answered
        self.model = None                   # id of the model that may try, if any
        self.moves = []                     # [call number, phase, reason]
        self.checks = []                    # [key, wrong] of the last checks of the model that served
        self.live_calls = self.live_unsure = 0
        self.new, self.new_score = None, 0.0  # the watch on new answers, off until a model goes live
        self.check_fails = self.check_wait = 0  # failed checks in a row and local answers to wait before the next check
        self.proved = False                 # the checks since the takeover prove that the error is under the limit
        self.due = 0.0                      # once the error is proved a check is due at 1
        self.passed = [0, 0, 0.0]           # unsure calls that taught the usual share, those that differed, the CUSUM. See passed_on()
        self.approval = False               # a model that passes its trial waits for approve()
        self.pending = None                 # [threshold, unsure share, answers] of the model that waits
        self._start_shadow()

    @classmethod
    def load(cls, state):
        group = cls()
        vars(group).update(state)
        return group

    def _start_shadow(self):
        self.samples = []      # [key, doubt, wrong] of the shadow calls in the current step
        self.answers = {}      # how often the small model gave each short answer in the current step
        self.old = []          # keys of the messages that picked the threshold or trained the model
        self.threshold = None  # picked first, then tested on new calls
        self.tests = 0         # tests done so far
        self.proof = None      # the numbers that let it take over
        self.paused = False    # it served and is compared again after too many unsure calls
        self.kept = False      # the pause does not end by itself, see keep_paused()

    def _move(self, phase, reason):
        self.phase, self.epoch = phase, self.epoch + 1
        self.moves.append([self.calls, phase, reason])

    def new_model(self, model, held_out=(), trained_on=(), aim=AIM):
        """A new or retrained model may try, with its own risk budget. None takes the model away.

        held_out: [key, doubt, wrong] of logged calls that the model was not trained on. They pick the
        threshold at once, so the shadow calls only have to test it. trained_on: keys of the messages in its
        training. Neither these nor the held-out ones count as proof when they come again. aim: as in pick().
        """
        self.model = model
        self._start_shadow()
        if held_out and not self._start_tests(held_out, trained_on, aim):
            return
        if self.phase != "cold":
            self._move(*("shadow", "a new model may try") if model else ("waiting", "there is no model"))

    def arrive(self):
        """Count a call and return the phase that decides how it is handled."""
        self.calls += 1
        if self.phase == "cold" and self.calls > self.hot_after:
            hot = f"hot after {self.hot_after} calls"
            self._move("shadow" if self.model else "waiting", hot)
        return self.phase

    # Shadow phase

    def shadow(self, epoch, key, doubt, wrong, label=None):
        """The result of one shadow call. label: the small model's answer as a label (guard.label) or None."""
        if self.phase != "shadow" or epoch != self.epoch or self.kept:
            return
        self.samples = (self.samples + [[key, doubt, wrong]])[-KEEP:]
        if self.paused:
            return self._after_pause() if len(self.samples) >= PAUSE_CALLS or self._sure(math.inf).separate >= PICK else None
        if label is not None:
            self.answers[label] = self.answers.get(label, 0) + 1
        need = PICK if self.threshold is None else CONFIRM[self.tests]
        if len(self.samples) >= need and self._sure(math.inf).separate >= need:
            if self.threshold is not None:
                return self._confirm()
            self._start_tests(self.samples)

    def _sure(self, threshold):
        return Tally([(k, w) for k, d, w in self.samples if d <= threshold], set(self.old))

    def pick(self, samples, aim=AIM):
        """The threshold that fits these calls, or None. The same calls must not prove it too.

        The threshold with the luckiest calls looks better than it is, so a bound on the calls that
        picked it is too low. New calls have no such luck and one plain bound on them is right.
        It aims at a part of the limit because a model right at the limit could never prove itself.
        """
        doubts = sorted(d for _, d, _ in samples)
        fits = [d for d in doubts[math.ceil(MIN_SHARE * len(doubts)) - 1:]
                if d < math.inf and Tally([(k, w) for k, e, w in samples if e <= d]).rate <= self.limit * aim]
        return fits[-1] if fits else None

    def _start_tests(self, samples, trained_on=(), aim=AIM):
        """Pick the threshold on these calls, if one fits, and test it on new ones from now on."""
        self.threshold = self.pick(samples, aim)
        if self.threshold is None:
            self._move("waiting", "refused: wrong too often even when it is sure")
            return False
        self.old = sorted({k for k, _, _ in samples}.union(trained_on))
        self.samples, self.answers = [], {}
        return True

    def _confirm(self):
        """Test the threshold on new calls at fixed points. Each point gets an equal part of the risk."""
        self.tests += 1
        sure = self._sure(self.threshold)
        bound = sure.bound(RISK / len(CONFIRM))
        if bound <= self.limit:
            self.proof = dict(calls=sure.calls, wrong=sure.wrong, separate=sure.separate, rate=sure.rate, bound=bound)
            unsure = 1 - sure.calls / len(self.samples)
            if self.approval:
                self.pending = [self.threshold, unsure, self.answers]
                self._move("pending", "passed the trial and waits for approval")
            else:
                self.go_live(self.threshold, unsure, self.answers)
        elif self.tests == len(CONFIRM):
            self._move("waiting", "refused: its error is not shown to be under the limit")

    def _pause(self):
        """The big model answers all calls while the small one shows on new messages if anything changed."""
        self.paused, self.samples, self.old = True, [], []
        self._move("shadow", "paused: too many unsure calls, so it is compared on new messages first")

    def keep_paused(self, keep):
        """Whether a pause of now waits for a person. Without it the small model serves again when nothing changed."""
        if self.paused and keep != self.kept:
            self.kept, self.samples = keep, []
            self._move("shadow", "kept paused: a person has to start it again" if keep else "compared again: the pause may end by itself")

    def _after_pause(self):
        """Serve again when the share of unsure calls is near the normal one and the error of the sure ones is under the limit."""
        self.paused = False
        sure = self._sure(self.threshold)
        unsure = 1 - sure.calls / len(self.samples)
        most = PAUSE_ODDS * self.unsure / (1 - self.unsure)
        if unsure > most / (1 + most):
            self._move("waiting", "moved back: too many unsure calls")
        elif sure.rate > self.limit:
            self._move("waiting", "moved back: wrong too often after too many unsure calls")
        else:
            checks, checked = self.checks, self.checked
            # The share of the trial stays the measure of the alarm and of the next pause, so a slow change cannot raise it
            self.go_live(self.threshold, self.unsure, self.answers, "nothing changed: it is as sure and as right as before")
            self.checks, self.checked = checks, checked  # what it got wrong before the pause still counts

    # Live phase

    def approve(self):
        """A person approved the model that passed its trial, so it starts to serve."""
        if self.phase != "pending":
            raise ValueError(f"no model waits for approval. The group is {self.phase}")
        self.go_live(*self.pending, reason="approved by hand")

    def serve(self, model, threshold, unsure, answers, proof, reason):
        """Serve with an earlier model at once, with the threshold, the answers and the proof of its own trial."""
        self.model, self.proof = model, proof
        self.go_live(threshold, unsure, answers, reason)

    def stop(self, reason):
        """All calls go to the big model until a new model passes its trial."""
        self.paused = self.kept = False
        self._move("waiting", reason)

    def go_live(self, threshold, unsure, answers=None, reason="the upper bound of its error is under the limit"):
        """Start to serve. unsure: the normal share of unsure calls. answers: {label: count} of the trial.

        A second CUSUM watches the share of calls whose answer the small model never gave in the trial.
        A new kind of message often gets such answers. Its normal share is the answers seen once over all
        (Good-Turing), taken high. When it is not well under NEW_SHARE, as for free text, the watch is off.
        """
        self.threshold, self.pending, self.paused, self.kept = threshold, None, False, False
        self.samples, self.old = [], []
        self.unsure = min(0.98, max(0.02, unsure))
        self.score = 0.0   # CUSUM over the unsure calls
        self.answers = dict(answers or {})
        calls = sum(self.answers.values())
        new = upper_bound(sum(n == 1 for n in self.answers.values()), calls, NEW_RISK) if calls else 1.0
        self.new = new if new < NEW_SHARE / 2 else None
        if self.new is None:
            self.answers = {}
        self.new_score = 0.0
        self.burst = 0     # local answers that must be checked
        self.check_fails = self.check_wait = 0
        self.checks = []
        self.checked = 0   # checks since the takeover
        self.proved = False
        self.due, self.passed = 0.0, [0, 0, 0.0]
        self.live_calls = self.live_unsure = 0
        self._move("live", reason)

    def live(self, epoch, doubt, rng, label=None, again=False):
        """Decide one call: "big", "local" or "check" (serve the local answer and compare it).

        label: the small model's answer as a label (guard.label) or None.
        again: the app repeats a call that the big model failed on. It counted the first time and says nothing about a change.
        """
        if self.phase != "live" or epoch != self.epoch:
            return "big"
        sure = doubt <= self.threshold
        if not again:
            self.live_calls += 1
            self.live_unsure += not sure
            odds = ODDS * self.unsure / (1 - self.unsure)
            self.score = cusum(self.score, not sure, self.unsure, odds / (1 + odds))
        if label is not None and self.new is not None and not again:
            self.new_score = cusum(self.new_score, label not in self.answers, self.new, NEW_SHARE)
        if self.score >= ALARM:
            self._pause()
        elif self.new_score >= NEW_ALARM:
            self._move("waiting", "moved back: too many answers that it never gave in its trial")
        if not sure or self.phase != "live":
            return "big"
        self.local += 1
        if self.check_wait > 0:
            self.check_wait -= 1
            return "local"
        if self.burst > 0:
            self.burst -= 1
            return "check"
        if not self.proved or self.live_calls <= FIRST:
            return "check" if rng.random() < (PROVED_RATE if self.proved else CHECK_RATE) else "local"
        self.due += PROVED_RATE
        if self.due < 1:
            return "local"
        # Pure chance leaves long gaps, so each one is 0.5 to 1.5 times the usual. A smaller range gets in step with calls that come in a cycle
        self.due = 0.5 - rng.random()
        return "check"

    def passed_on(self, epoch, wrong):
        """The result of an unsure call. The app got the big model's answer, so this comparison costs nothing.

        When these answers differ more often than usual the next FEW sure ones are checked. Only those checks can move
        the calls back. The usual share is learned from PICK unsure calls and again after each alarm.
        """
        if self.phase != "live" or epoch != self.epoch or not self.proved or self.live_calls <= FIRST:
            return
        seen, differ, score = self.passed
        if seen < PICK or differ > 0.98 * seen:  # when nearly all differ, as with free text, a change cannot show
            self.passed = [seen + 1, differ + wrong, 0.0]
            return
        usual = max(0.02, differ / seen)
        odds = ODDS * usual / (1 - usual)
        self.passed[2] = cusum(score, wrong, usual, odds / (1 + odds))
        if self.passed[2] >= ALARM:
            self.burst = max(self.burst, FEW)
            self.passed = [0, 0, 0.0]

    def check(self, epoch, key, wrong):
        """The result of one checked local answer."""
        if self.phase != "live" or epoch != self.epoch:
            return
        self.check_fails = self.check_wait = 0
        self.checks = (self.checks + [[key, wrong]])[-RECENT:]
        self.checked += 1
        if wrong:
            close = sum(w for _, w in self.checks[-CLOSE:]) > 1
            self.burst = max(self.burst, BURST if close else FEW)
        recent = sum(w for _, w in self.checks[-WINDOW:])
        if recent >= too_many(self.limit):
            self._move("waiting", f"moved back: {recent} wrong in the last {WINDOW} checks")
        elif self.checked % LOOK_EVERY == 0:
            tally = Tally(self.checks)
            self.proved = tally.bound() <= self.limit
            if tally.rate > self.limit:
                self._move("waiting", "moved back: the checked error is over the limit")

    def check_failed(self, epoch):
        """The big model did not answer a check, so the next check waits for 1, 2, 4 ... local answers."""
        if self.phase == "live" and epoch == self.epoch:
            self.check_fails += 1
            self.check_wait = min(CHECK_WAIT, 2 ** min(self.check_fails - 1, 6))
            self.burst += 1  # the failed check is still owed

    def report(self):
        """The numbers for the user. The error is None until something was checked."""
        shadow = self.phase == "shadow"
        unsure = error = progress = None
        if shadow:
            all_calls = self._sure(math.inf)
            picked = self.threshold is not None
            need = CONFIRM[self.tests] if picked and not self.paused else PICK
            progress = dict(step="confirm" if picked else "pick", separate=all_calls.separate, need=need, calls=all_calls.calls)
            if picked and self.samples:
                error = self._sure(self.threshold)
                unsure = 1 - error.calls / all_calls.calls
        elif self.live_calls:
            error = Tally(self.checks)
            unsure = self.live_unsure / self.live_calls
        if error is not None:
            error = dict(calls=error.calls, separate=error.separate, wrong=error.wrong, rate=error.rate if error.calls else None, bound=error.bound())
        return dict(phase=self.phase, limit=self.limit, calls=self.calls, local=self.local, big=self.calls - self.local,
                    unsure_share=unsure, checked_error=error, takeover_proof=self.proof, shadow_progress=progress)

    def mark(self):
        """Changes when the next point of the charts is due."""
        return self.calls // POINT_EVERY, self.epoch

    def point(self):
        """One point of the dashboard's charts. At a takeover the error is the one that was proved."""
        report = self.report()
        error = report["checked_error"] or (self.proof if self.phase == "live" else None) or {}
        return dict(call=self.calls, local=self.local, phase=self.phase, compared=error.get("calls", 0), wrong=error.get("wrong", 0),
                    rate=error.get("rate"), bound=error.get("bound"))
