/**
 * White-box tests for optimizer function cloning.
 *
 * Regression for the shallow-clone bug: `cloneFunction` used to copy only
 * the `asm` array (`{...func, asm: [...func.asm]}`), so all instruction
 * objects (and their `debug` counters / dependency fields) were shared
 * between the baseline, competing candidates and accepted results.
 * Reordering or cost-evaluating one candidate mutated other candidates and
 * the baseline.
 */
import {asm, asmNOP, ASM_TYPE} from "../../lib/intsructions/asmWriter.js";
import {asmInitDeps} from "../../lib/optimizer/asmScanDeps.js";
import {buildChains} from "../../lib/optimizer/accChains.js";
import {evalFunctionCost} from "../../lib/optimizer/eval/evalCost.js";
import {cloneAsmFunction, reorderRound} from "../../lib/optimizer/asmOptimizer.js";

/**
 * Builds a small but realistic function with scalar dependencies, a
 * load/store pair, a branch and a delay-slot NOP so reorder steps have
 * something to work with.
 * @returns {ASMFunc}
 */
function buildBaseFunc() {
  const lines = [
    asm("addiu", ["$t0", "$zero", "1"]),
    asm("addiu", ["$t1", "$zero", "2"]),
    asm("addu", ["$t0", "$t0", "$t1"]),
    asm("addu", ["$t1", "$t1", "$t0"]),
    asm("sw", ["$t0", "0($sp)"]),
    asm("lw", ["$t2", "0($sp)"]),
    asm("jr", ["$ra"]),
    asmNOP(),
  ];
  const func = {name: "isolate", type: "function", argSize: 0, asm: lines};
  asmInitDeps(func);
  return func;
}

/**
 * Builds a function containing a movable $acc chain (vmulf writes $acc,
 * vmacf reads+writes it) to verify clone graph identity is preserved.
 * @returns {ASMFunc}
 */
function buildChainFunc() {
  const lines = [
    asm("vmulf", ["$v01", "$v02", "$v03"]),
    asm("vmacf", ["$v04", "$v05", "$v06"]),
    asm("jr", ["$ra"]),
    asmNOP(),
  ];
  const func = {name: "chain", type: "function", argSize: 0, asm: lines};
  asmInitDeps(func);
  buildChains(func.asm);
  return func;
}

describe("Optimizer clone - candidate isolation", () =>
{
  test("cloneAsmFunction copies every instruction object and nested state", () => {
    const base = buildBaseFunc();
    const candA = cloneAsmFunction(base);
    const candB = cloneAsmFunction(base);

    expect(candA).not.toBe(base);
    expect(candA.asm).not.toBe(base.asm);
    expect(candB.asm).not.toBe(base.asm);

    for(let i = 0; i < base.asm.length; ++i) {
      expect(candA.asm[i]).not.toBe(base.asm[i]);
      expect(candB.asm[i]).not.toBe(base.asm[i]);
      expect(candA.asm[i].debug).not.toBe(base.asm[i].debug);
      expect(candB.asm[i].debug).not.toBe(base.asm[i].debug);
      // Nested mutable arrays must not be shared either.
      expect(candA.asm[i].args).not.toBe(base.asm[i].args);
      expect(candA.asm[i].depsSourceIdx).not.toBe(base.asm[i].depsSourceIdx);
    }

    // No instruction object may be shared across the three graphs.
    const allObjects = [...base.asm, ...candA.asm, ...candB.asm];
    expect(new Set(allObjects).size).toBe(base.asm.length * 3);
  });

  test("reordering and cost evaluation on one candidate never mutates baseline or a sibling", () => {
    const base = buildBaseFunc();
    const baseSnapshot = structuredClone(base);

    const candA = cloneAsmFunction(base);
    const candB = cloneAsmFunction(base);
    const candBSnapshot = structuredClone(candB);

    // Exercise candidate A heavily: many reorder rounds (each performs
    // random reorder steps + cost evaluation that writes debug fields).
    for(let round = 0; round < 10; ++round) {
      const result = reorderRound(candA);
      expect(typeof result.cost).toBe("number");
      // The returned snapshot must be its own array of own objects.
      expect(result.asm).not.toBe(candA.asm);
      expect(result.asm[0]).not.toBe(candA.asm[0]);
    }
    evalFunctionCost(candA);

    // Candidate A was actually evaluated/mutated (cycle counters are written
    // for every OP), while baseline and the pristine sibling are untouched.
    expect(candA).not.toEqual(baseSnapshot);
    expect(base).toEqual(baseSnapshot);
    expect(candB).toEqual(candBSnapshot);

    // Specifically the fields the optimizer mutates must stay at their
    // initial values on the baseline and the unused sibling.
    for(const instr of base.asm) {
      expect(instr.debug.reorderCount).toBe(0);
      expect(instr.debug.cycle).toBe(0);
      expect(instr.debug.paired).toBeUndefined();
      expect(instr.debug.stall).toBeUndefined();
    }
    for(const instr of candB.asm) {
      expect(instr.debug.reorderCount).toBe(0);
      expect(instr.debug.cycle).toBe(0);
    }
  });

  test("cost evaluation of a second candidate is confined to that candidate", () => {
    const base = buildBaseFunc();
    const baseSnapshot = structuredClone(base);
    const candA = cloneAsmFunction(base);
    const candB = cloneAsmFunction(base);
    const candBSnapshot = structuredClone(candB);

    evalFunctionCost(candA);
    evalFunctionCost(candB);

    expect(base).toEqual(baseSnapshot);
    // candB's evaluation writes its own debug cycle data...
    expect(candB).not.toEqual(candBSnapshot);
    expect(candB.asm.filter(i => i.type === ASM_TYPE.OP).every(i => typeof i.debug.cycle === "number")).toBe(true);
    // ...and candA's evaluation did not touch candB's instruction objects.
    expect(candB.asm[0]).not.toBe(candA.asm[0]);
  });

  test("deep clone preserves shared $acc chain identity within the clone", () => {
    const base = buildChainFunc();
    const baseLeader = base.asm[0];
    expect(baseLeader.chain).toBeDefined();
    expect(base.asm.filter(o => o.chain === baseLeader.chain)).toHaveLength(2);

    const cloned = cloneAsmFunction(base);
    const cloneLeader = cloned.asm[0];

    // The chain graph was cloned as a whole: members still share one chain
    // object inside the clone (chain moves rely on this identity)...
    expect(cloneLeader.chain).toBeDefined();
    const cloneMembers = cloned.asm.filter(o => o.chain === cloneLeader.chain);
    expect(cloneMembers).toHaveLength(2);
    expect(cloned.asm[1].chain).toBe(cloneLeader.chain);

    // ...but the clone's chain objects are independent from the baseline's.
    expect(cloneLeader.chain).not.toBe(baseLeader.chain);
    expect(cloned.asm[0]).not.toBe(base.asm[0]);

    // Reordering the cloned chain must not affect the baseline chain.
    reorderRound(cloned);
    expect(base.asm[0].chain).toBe(baseLeader.chain);
    expect(base.asm.filter(o => o.chain === baseLeader.chain)).toHaveLength(2);
  });
});
