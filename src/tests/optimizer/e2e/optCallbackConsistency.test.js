/**
 * Covers the live update callback of the optimization pipeline:
 *  - every callback must carry the FULL compilation result (all functions,
 *    function order, state section, debug info) produced by the same writer
 *    as the final return value;
 *  - the last callback must be byte-identical to the returned asm;
 *  - patchFunctions limits optimization to the listed functions while the
 *    others stay untouched;
 *  - a failure during optimization/callback must not poison global state,
 *    the next compilation starts from scratch.
 */
import {transpileSource} from "../../../lib/transpiler";
import {asmOptimize} from "../../../lib/optimizer/asmOptimizer.js";
import state from "../../../lib/state.js";

const SRC = `state { u32 FOO; vec16 BAR; }
function funcA()
{
  u32<$t0> a = load(FOO);
  u32<$t1> b = load(FOO);
  vec16<$v01> v1 = load(BAR).xyzwxyzw;
  vec16<$v02> v2 = v1 * v1.x;
  vec16<$v03> v3 = v2 + v1;
  a += 2;
  b += a;
  store(v3, BAR);
  store(a, FOO);
  store(b, FOO, 4);
}
function funcB()
{
  u32<$t0> a = load(FOO);
  u32<$t1> b = load(FOO, 4);
  a += 2;
  b += a;
  a = a * 2;
  store(a, FOO);
  store(b, FOO, 8);
}
function funcC()
{
  u32<$t0> a = 1;
  u32<$t1> b = 2;
  a += b;
  b = b + a;
  store(a, FOO, 12);
  store(b, FOO, 16);
}`;

const ALL_FUNCS = ["funcA", "funcB", "funcC"];

const BASE_CONFIG = {
  rspqWrapper: true,
  optimize: true,
  reorder: true,
  optSeed: 1,
  optIters: 2,
};

/**
 * Extracts a top-level (column-0) function block from written ASM.
 * @param {string} asm
 * @param {string} name
 * @returns {string}
 */
function extractFunctionBlock(asm, name) {
  const lines = asm.split("\n");
  const start = lines.findIndex(line => line === name + ":");
  if(start === -1) throw new Error(`Function label '${name}:' not found in asm`);
  let end = lines.length;
  for(let i = start + 1; i < lines.length; ++i) {
    if(/^[A-Za-z_][A-Za-z0-9_]*:/.test(lines[i])) {
      end = i;
      break;
    }
  }
  return lines.slice(start, end).join("\n");
}

/**
 * Runs a compilation and collects every callback payload.
 * @param {string} source
 * @param {object} config
 * @param {function|undefined} [onCall]
 * @returns {Promise<{calls: any[], result: any}>}
 */
async function compileCollect(source, config, onCall = undefined) {
  const calls = [];
  const result = await transpileSource(source, config, (data) => {
    calls.push(data);
    if(onCall)onCall(data, calls.length);
  });
  return {calls, result};
}

describe("Optimizer update callbacks - multi-function consistency", () =>
{
  test("every callback contains the complete ordered compilation (state + all functions)", async () => {
    const {calls, result} = await compileCollect(SRC, BASE_CONFIG);

    // The seeded run improves all three functions, so several callbacks fire.
    expect(calls.length).toBeGreaterThanOrEqual(2);

    for(const call of calls) {
      expect(typeof call.asm).toBe("string");
      expect(call.asm.length).toBeGreaterThan(0);

      // Same payload shape as the final result (writer output + debug maps).
      expect(call).toHaveProperty("debug.lineMap");
      expect(call).toHaveProperty("debug.lineCycleMap");
      expect(call).toHaveProperty("asmUnoptimized");

      // Every function of the compilation is present in EVERY callback.
      for(const name of ALL_FUNCS) {
        // extractFunctionBlock throws with a descriptive message if missing.
        extractFunctionBlock(call.asm, name);
      }

      // Function order is preserved and the state/header section precedes code.
      const lines = call.asm.split("\n");
      const lineOf = label => lines.findIndex(line => line === label + ":");
      const stateLine = lines.findIndex(line => line.includes("RSPQ_BeginSavedState"));
      expect(stateLine).toBeGreaterThanOrEqual(0);
      expect(lineOf("funcA")).toBeGreaterThan(stateLine);
      expect(lineOf("funcA")).toBeLessThan(lineOf("funcB"));
      expect(lineOf("funcB")).toBeLessThan(lineOf("funcC"));
      expect(lineOf("funcC")).toBeLessThan(lines.findIndex(line => line === "OVERLAY_CODE_END:"));
    }

    // Each participating function's rendered block actually progresses across
    // the callback stream (the original bug showed only the current function
    // updating while the others stayed stale).
    for(const name of ALL_FUNCS) {
      const variants = new Set(calls.map(call => extractFunctionBlock(call.asm, name)));
      if(variants.size < 2) {
        throw new Error(`function ${name} stayed identical across ${calls.length} callbacks`);
      }
      expect(variants.size).toBeGreaterThanOrEqual(2);
    }

    // The final returned document itself has all functions in order.
    for(const name of ALL_FUNCS) {
      expect(() => extractFunctionBlock(result.asm, name)).not.toThrow();
    }
  }, 30_000);

  test("the last callback is exactly identical to the final returned asm", async () => {
    // Several seeded runs, including configurations where the optimizer
    // accepts equal-cost variants after its last improvement notification
    // (those produced a stale last callback before the fix).
    const configs = [
      {...BASE_CONFIG},                                   // seed 1, 2 iters
      {...BASE_CONFIG, optSeed: 7, optIters: 5},           // seed 7, 5 iters
      {...BASE_CONFIG, optSeed: 21, optIters: 4},
    ];

    for(const config of configs) {
      const {calls, result} = await compileCollect(SRC, config);
      expect(calls.length).toBeGreaterThan(0);

      const last = calls[calls.length - 1];
      // Strict string equality: same writer, same final state.
      expect(last.asm).toBe(result.asm);
      // The terminal callback hands over the exact result object.
      expect(last).toBe(result);
    }
  }, 60_000);

  test("final-callback consistency also holds with debug info enabled", async () => {
    const config = {...BASE_CONFIG, optSeed: 3, optIters: 3, debugInfo: true};
    const {calls, result} = await compileCollect(SRC, config);
    expect(calls.length).toBeGreaterThan(0);

    for(const call of calls) {
      // Debug comments are part of the shared writer output and must appear
      // in callback asm just like in the final result.
      expect(call.asm).toContain("## L:");
    }
    expect(calls.at(-1).asm).toBe(result.asm);
    expect(calls.at(-1).debug).toEqual(result.debug);
  }, 30_000);

  test("consistency holds in time-based optimization mode (coalesced loop)", async () => {
    const config = {...BASE_CONFIG, optSeed: 11, optIters: undefined, optimizeTime: 150};
    delete config.optIters;
    const {calls, result} = await compileCollect(SRC, config);
    expect(calls.length).toBeGreaterThan(0);
    for(const call of calls) {
      for(const name of ALL_FUNCS) {
        expect(() => extractFunctionBlock(call.asm, name)).not.toThrow();
      }
    }
    expect(calls.at(-1).asm).toBe(result.asm);
  }, 60_000);

  test("patchFunctions: only the listed function is optimized, others stay byte-identical", async () => {
    const patchConfig = {...BASE_CONFIG, optSeed: 5, optIters: 3, patchFunctions: ["funcA"]};
    const {calls, result} = await compileCollect(SRC, patchConfig);

    // Independent unoptimized reference (optimize disabled -> no patterns,
    // no reorder, exactly the normalized ast2asm output).
    const raw = await transpileSource(SRC, {rspqWrapper: true, optimize: false});

    const rawB = extractFunctionBlock(raw.asm, "funcB");
    const rawC = extractFunctionBlock(raw.asm, "funcC");
    const rawA = extractFunctionBlock(raw.asm, "funcA");

    for(const call of calls) {
      // Full document is still reported...
      for(const name of ALL_FUNCS) {
        extractFunctionBlock(call.asm, name);
      }
      // ...but non-participating functions are kept exactly as generated.
      expect(extractFunctionBlock(call.asm, "funcB")).toBe(rawB);
      expect(extractFunctionBlock(call.asm, "funcC")).toBe(rawC);
    }

    expect(extractFunctionBlock(result.asm, "funcB")).toBe(rawB);
    expect(extractFunctionBlock(result.asm, "funcC")).toBe(rawC);

    // The patched function actually participated and was changed.
    expect(extractFunctionBlock(result.asm, "funcA")).not.toBe(rawA);

    // And the terminal callback still matches the final result.
    expect(calls.at(-1).asm).toBe(result.asm);
  }, 30_000);

  test("a throwing callback aborts the run but the next compilation starts clean", async () => {
    // Independent clean reference runs with the same callback contract.
    const cleanBefore = await compileCollect(SRC, BASE_CONFIG);

    const failingCb = () => {
      throw new Error("simulated callback failure");
    };
    await expect(transpileSource(SRC, BASE_CONFIG, failingCb))
      .rejects.toThrow("simulated callback failure");

    // The next compilation must succeed and match the independent runs
    // (same fixed seed -> deterministic, no half-updated global state).
    const recovery = await compileCollect(SRC, BASE_CONFIG);
    const cleanAfter = await compileCollect(SRC, BASE_CONFIG);

    expect(recovery.calls.length).toBeGreaterThan(0);
    expect(recovery.result.asm).toBe(cleanBefore.result.asm);
    expect(recovery.result.asm).toBe(cleanAfter.result.asm);
    expect(recovery.calls.at(-1).asm).toBe(recovery.result.asm);
  }, 30_000);

  test("an optimizer failure does not poison the global state of the next compile", async () => {
    const clean = await compileCollect(SRC, BASE_CONFIG);

    // Directly drive the optimizer with a malformed function: it must throw.
    state.reset({reorder: true, optSeed: 1, optIters: 1});
    await expect(asmOptimize({name: "BrokenFunc"}, undefined)).rejects.toThrow();

    // A normal multi-function compilation afterwards works from scratch and
    // matches the independent control run.
    const recovery = await compileCollect(SRC, BASE_CONFIG);
    expect(recovery.result.asm).toBe(clean.result.asm);
    expect(recovery.result.asm).toContain("funcA:");
    expect(recovery.result.asm).toContain("funcB:");
    expect(recovery.result.asm).toContain("funcC:");
    expect(recovery.calls.at(-1).asm).toBe(recovery.result.asm);
  }, 30_000);
});
