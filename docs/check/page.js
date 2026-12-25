// The page around check.js. It sends nothing and stores nothing. The calls are text on the page until the tab closes or another file comes.

// The files of the page are here now. From here on the browser loads no script from the web either, not even from this site.
const rule = document.createElement("meta");
rule.httpEquiv = "Content-Security-Policy";
rule.content = "script-src blob:";
document.head.append(rule);

const $ = id => document.getElementById(id);
const count = (n, one, many = one + "s") => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
const sample = new File([SAMPLE], "sample.jsonl"), drop = $("drop");
// The made-up model has no list price. So the sample has one and counts as the calls of one day, as in the command that the page shows
const SAMPLE_OPTIONS = { price: { input: 2.5, output: 10 }, days: 1 };
let worker = null, chosen = [], given = {}, asked = null;  // given: the prices and the days of the visitor. asked: the model whose price is missing

function element(name, text) {
  const made = document.createElement(name);
  made.textContent = text;
  return made;
}

function status(text, bad = false) {
  $("status").textContent = text;
  $("status").classList.toggle("bad", bad);
}

/** The worker comes from a text on this page, so the rule of the page that forbids every request holds for it too. */
function run(files, options = {}) {
  worker?.terminate();
  chosen = files;
  given = options;
  $("result").hidden = true;
  for (const id of ["now", "then", "big", "right", "stays", "table", "notes"]) $(id).replaceChildren();
  if (!options.question) {
    $("columns").hidden = true;
    for (const id of ["question", "answer"]) $(id).replaceChildren();
  }
  status("Reading ...");
  const code = `const check = (${checker})(${JSON.stringify(LIST)});
    onmessage = async ({ data: [files, options] }) => {
      let last = 0, learns = false;
      const progress = part => {
        if (part === 1) learns = true;
        else if (Math.abs(part - last) < 0.01) return;
        postMessage({ learns, part: last = part === 1 ? 0 : part });
      };
      try { postMessage({ found: await check(files, options, progress) }); }
      catch (error) { postMessage({ error: error.message }); }
    };`;
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" })), mine = worker = new Worker(url);
  const end = () => {
    mine.terminate();
    URL.revokeObjectURL(url);
  };
  mine.onmessage = ({ data }) => {
    if ("part" in data) return status(`${data.learns ? "A tiny AI learns from most of your answers and tries the rest" : "Reading"} ... ${Math.floor(100 * data.part)}%`);
    end();
    if (data.error) return status(data.error, true);
    data.found.kind === "columns" ? ask(data.found.columns) : show(data.found);
  };
  mine.onerror = () => {
    end();
    status("This file is too much for a browser tab. Use promptjit check on your computer.", true);
  };
  mine.postMessage([files, options]);
}

function ask({ names, first, question, answer }) {
  for (const [id, picked] of [["question", question], ["answer", answer]]) {
    $(id).replaceChildren(...names.map((name, i) => new Option(first[i] ? `${name}: ${first[i].slice(0, 40)}` : name, name)));
    $(id).value = picked;
  }
  $("columns").hidden = false;
  status("");
  $("question").focus();
}

const quoted = text => /^[\w.\/-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`;

/** The command that gives the same result on the computer of the visitor. */
function command(found) {
  const { price, own = [], days } = given, parts = ["promptjit check"];
  if (price) parts.push(`--price ${price.input} ${price.output}`);
  for (const [model, { input, output }] of own) parts.push(`--price ${quoted(model)} ${input} ${output}`);
  if (days) parts.push(`--days ${days}`);
  parts.push(...chosen[0] === sample ? ["--sample"] : chosen.map(file => quoted(file.name)));
  if (found.kind === "table") parts.push(`--question ${quoted(found.columns.question)} --answer ${quoted(found.columns.answer)}`);
  return "pip install promptjit\n" + parts.join(" ");
}

function show(found) {
  const isSample = chosen[0] === sample, isTable = found.kind === "table", { bill, prompts } = found, tried = prompts.filter(p => p.take);
  const take = isTable ? tried[0]?.range && tried[0].take : found.take, range = isTable ? tried[0]?.range : found.spread;
  const why = take ? "" : nothing(found, isTable);
  if (!bill && !take && !(found.ask?.price ?? null) && !tried.length) {
    $("columns").hidden ||= !isTable;
    return status([why, ...notesOf(found, isTable).slice(0, 3)].join(" "), true);
  }
  status("");

  // First what the visitor came for: the bill now, the bill then and the range
  $("bills").hidden = !bill;
  $("big").hidden = Boolean(bill) || !take;
  $("bills").lastElementChild.hidden = !bill?.then;
  const calls = `${isSample ? "these" : "your"} ${count(found.all, isTable ? "row" : "call")}`;
  if (bill) {
    $("now").textContent = bill.now;
    $("then").textContent = bill.then || "";
    $("now-unit").textContent = $("then-unit").textContent = bill.unit.trim();
  } else if (take) $("big").textContent = take;
  $("says").textContent = bill?.then ? `That is ${bill.less} less. A tiny AI of your own could take ${take} of ${calls}.` : take ? `of ${calls} could go to a tiny AI of your own.` :
    `This check found no work for a tiny AI in ${calls} yet.`;
  const [most, least] = bill?.from || [];
  $("range").textContent = bill?.then ? (most[1] === least[1] ? "" : `The range: your bill then is between ${least[0]} and ${most[0]}${bill.unit}. That is ${most[1]} to ${least[1]} less.`) :
    take && range ? `The range is ${range}.` : why;
  const wrong = [...new Set(tried.filter(p => p.wrong).map(p => p.wrong))].sort((a, b) => parseFloat(a) - parseFloat(b)).filter((_, i, all) => !i || i === all.length - 1).join(" to ");
  const notes = notesOf(found, isTable), holds = notes.find(note => note.startsWith("The bill holds")), lost = notes.find(note => note.includes("could not be read"));
  $("more").textContent = [isSample && "These calls are made up: one day of a shop at $2.50 and $10 for one million tokens in and out.", holds, lost,
    take && `In its trials ${wrong} of its answers were not the ones in ${isSample ? "the log" : "your file"}.`, bill?.then && "Your own computer is not in the bill.", take && "This is a forecast and no proof. promptjit tests a tiny AI on new calls before it gets any work."].filter(Boolean).join(" ");

  asked = found.ask?.price ?? null;
  const days = Boolean(found.ask?.days);
  $("gaps").hidden = asked === null && !days;
  $("gaps-title").textContent = asked === null ? "How many days are in this log? Then you see the bill of a year." :
    asked ? `What do you pay for ${asked}? promptjit knows no price for it.` : "What do you pay for your big AI? This log does not say it.";
  for (const [name, wanted] of [["price", asked !== null], ["days", days]]) for (const label of document.querySelectorAll(`#gaps .${name}`)) {
    label.hidden = !wanted;
    label.firstElementChild.required = wanted;
    label.firstElementChild.value = "";
  }

  $("notes").replaceChildren(...notes.map(note => element("li", note)));
  if (tried.length) {
    const grid = document.createElement("table"), line = (cells, name) => {
      const row = document.createElement("tr");
      row.append(...cells.map(cell => element(name, cell)));
      return row;
    };
    grid.append(line(["calls", "could take", "range", "wrong", "tried on", isTable ? "table" : "prompt"], "th"), ...prompts.map(p =>
      line([p.calls.toLocaleString("en-US"), p.take || "cannot tell", p.range || "", p.wrong || "", p.asked?.toLocaleString("en-US") || "", p.name], "td")));
    $("table").replaceChildren(grid);
  }
  for (const side of ["right", "stays"]) {
    $(side).replaceChildren(...found[side].map(({ message, answer }) => {
      const li = document.createElement("li");
      li.append(element("span", message), element("b", answer));
      return li;
    }));
    $(side).parentElement.hidden = !found[side].length;
  }
  $("command").textContent = command(found);
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

/** What was counted and what was not, one sentence each. */
function notesOf(found, isTable) {
  const { broken, prompts } = found, notes = [];
  if (isTable) {
    if (broken.length) notes.push(`${count(broken.length, "row")} left out, such as ${count(broken.filter(reason => reason === broken[0]).length, "row")} with this: ${broken[0]}.`);
  } else {
    notes.push(...found.rows.filter(([name]) => name === "price" || !name).map(([, text], i) => i ? text : `Price: ${text}`));
    notes.push(...found.notes.filter(note => !note.startsWith("To add ")).map(note => note.replaceAll("big model", "big AI").replace("tried above", "tried")));
    if (found.guessed) notes.push(`${count(found.guessed, "call")} had no token counts in the log, so the tokens were counted from the text.`);
    if (broken.length) notes.push(`${count(broken.length, "line")} could not be read, such as ${broken[0]}.`);
    if (found.left.length) notes.push(`Left out on purpose: ${found.left.join(", ")}.`);
    if (found.big.length) notes.push(`Only the big AI can answer ${count(found.big.reduce((n, [some]) => n + some, 0), "call")}: ${found.big.map(([, text]) => text).join(", ")}.`);
    if (found.missing) notes.push(`${count(found.missing, "call")} had no whole answer.`);
    if (found.changing) notes.push(`${count(found.changing, "call")} came with a system prompt that is hardly ever used again. No tiny AI can learn those. Move the part that changes to the user message.`);
    if (found.ready > prompts.length) notes.push("Only the three busiest prompts were tried.");
  }
  for (const p of prompts) if (p.missed?.length) notes.push(`"${p.name}": of the calls that it took it got ${p.missed.join(" and ")} wrong. If these calls matter leave them to the big AI.`);
  if (prompts.some(p => p.take)) notes.push("Several word models learned from most of the old answers and tried the rest. Wrong means that the answer was not the one in your file.");
  return notes;
}

/** Why there is no number. */
function nothing({ prompts, all, most, least, missing, big }, isTable) {
  const needed = prompts.find(p => p.needed)?.needed, only = big?.reduce((n, [some]) => n + some, 0);
  if (isTable && !all) return "No row has both a text and an answer. The check learns from old answers, so without them it cannot tell.";
  if (!isTable && only === all) return "No call here has a fixed prompt and a plain text answer, so a tiny AI cannot take any.";
  if (!isTable && missing === all - only) return "This log has no answers. The check learns from the old answers of the big AI, so without them it cannot tell.";
  if (most < least) return `The check needs ${least} different texts with an answer${isTable ? "" : " for one prompt"} and found ${most}.`;
  if (needed) return `There are ${needed[0]} different labels. About ${needed[1].toLocaleString("en-US")} answers would do, 10 for each label.`;
  if (prompts.some(p => p.take)) return "The tiny AI was wrong too often in its trials. More old answers can help.";
  return "This check cannot tell. It works for short answers that come again and again, such as labels. Yours are longer or differ too much.";
}

$("choose").onclick = () => $("file").click();
$("file").onchange = ({ target }) => {
  const files = [...target.files];
  target.value = "";  // so that the same file can be picked again
  if (files.length) run(files);
};
$("sample").onclick = () => run([sample], SAMPLE_OPTIONS);
$("columns").querySelector("form").onsubmit = event => {
  event.preventDefault();
  run(chosen, { question: $("question").value, answer: $("answer").value });
};
$("gaps").onsubmit = event => {
  event.preventDefault();
  const options = { ...given }, price = { input: Number($("input").value), output: Number($("output").value) };
  if (asked) options.own = [...given.own || [], [asked, price]];
  else if (asked !== null) options.price = price;
  if ($("days").value) options.days = Number($("days").value);
  run(chosen, options);
};
for (const name of ["dragover", "drop", "dragleave"]) addEventListener(name, event => {
  event.preventDefault();
  drop.classList.toggle("over", name === "dragover");
  if (name === "drop" && event.dataTransfer.files.length) run([...event.dataTransfer.files]);
});
