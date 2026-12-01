// Checks that the browser scoring code (demo/predict.js + demo/model_params.js) gives the same
// probabilities as scikit-learn's final model for all 303 rows.
// Run after train_eval.py:   node check_demo_parity.js
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const here = __dirname;
const ctx = {};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(here, "demo", "model_params.js"), "utf8"), ctx);
const { predictRisk } = require(path.join(here, "demo", "predict.js"));
const params = ctx.CARDIO_MODEL;

const rows = fs.readFileSync(path.join(here, "data", "processed.cleveland.data"), "utf8").trim().split("\n");
const sk = fs.readFileSync(path.join(here, "results", "final_lr_probs_all_rows.csv"), "utf8")
  .trim().split("\n").slice(1).map((l) => parseFloat(l.split(",")[1]));

let maxDiff = 0;
rows.forEach((line, i) => {
  const x = line.split(",").slice(0, 13).map((v) => (v.trim() === "?" ? NaN : parseFloat(v)));
  maxDiff = Math.max(maxDiff, Math.abs(predictRisk(params, x) - sk[i]));
});
console.log(`rows=${rows.length} max_abs_diff=${maxDiff}`);
if (rows.length !== sk.length || maxDiff > 1e-9) {
  console.error("PARITY CHECK FAILED");
  process.exit(1);
}
console.log("PARITY CHECK OK");
