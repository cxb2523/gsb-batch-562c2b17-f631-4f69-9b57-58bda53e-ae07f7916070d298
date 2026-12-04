/* eslint-disable @typescript-eslint/no-explicit-any */
import { AssignNode, ChainingCallsNode, ChainingObjectAccessNode } from './common';
import { Interpreter } from './interpreter';
import { Parser } from './parser';
import { Tokenizer } from './tokenizer';

/**
 * Regression contract for augmented assignments (`+=`, `-=`, `*=`, `/=`).
 *
 * The parser records the operator on an `AssignNode` (`AssignNode.op`), while
 * the evaluator must honour the following semantics for every target kind
 * (variable, object property, subscript/index):
 *
 *   1. The target expression is resolved exactly once: the container/object
 *      and the property name or index key (including any calls inside them)
 *      are evaluated a single time.
 *   2. The old value is read from that resolved location, the right-hand side
 *      is evaluated and the new value is computed.
 *   3. The new value is written back to the very same location: the original
 *      object/container and the original property/key. No new object or array
 *      is created for the write-back.
 *   4. If reading the old value or evaluating the right-hand side throws, no
 *      partial write happens and the error propagates through the normal
 *      `try` / `except` / `finally` chains.
 *
 * Every scenario below runs on both public execution entry points:
 *   - `Interpreter#eval`  (synchronous evaluator)
 *   - `Interpreter#evaluate` (asynchronous evaluator, `EvaluatorAsync`)
 */

type Mode = 'eval' | 'evaluate';

const MODES: Mode[] = ['eval', 'evaluate'];

describe('Augmented assignment: target evaluated once and written back in place', () => {
  let e: Interpreter;

  beforeEach(() => {
    e = Interpreter.create();
  });

  /** Runs a script on the requested path. The sync result is wrapped in a
   *  promise so callers can `await run(...)` uniformly for both modes. */
  const run = async (mode: Mode, script: string, scope: Record<string, unknown> = {}): Promise<unknown> => {
    if (mode === 'eval') {
      return e.eval(script, scope);
    }
    return e.evaluate(script, scope);
  };

  /** Asserts that a script throws on the sync path or rejects on the async
   *  path, with a message matching `matcher`. */
  const expectFailure = async (
    mode: Mode,
    script: string,
    scope: Record<string, unknown>,
    matcher: RegExp
  ): Promise<void> => {
    if (mode === 'eval') {
      expect(() => e.eval(script, scope)).toThrow(matcher);
    } else {
      await expect(e.evaluate(script, scope)).rejects.toThrow(matcher);
    }
  };

  describe('parser / AST conventions are unchanged', () => {
    it('records the operator on an AssignNode for every augmented assignment', () => {
      for (const op of ['+=', '-=', '*=', '/='] as const) {
        const ast = new Parser().parse(new Tokenizer().tokenize(`x ${op} 2`));
        const assign = ast.body[0] as AssignNode;

        expect(assign.type).toBe('assign');
        expect(assign.op).toBe(op.slice(0, 1));
        expect(assign.target.type).toBe('getSingleVar');
        expect((assign.target as any).name).toBe('x');
        expect(assign.source.type).toBe('const');
      }
    });

    it('keeps a chaining target (property and dynamic index) with the operator', () => {
      const propertyAst = new Parser().parse(new Tokenizer().tokenize('x.a += 1'));
      const propertyAssign = propertyAst.body[0] as AssignNode;
      expect(propertyAssign.type).toBe('assign');
      expect(propertyAssign.op).toBe('+');
      expect(propertyAssign.target.type).toBe('chainingCalls');
      expect(propertyAssign.source.type).toBe('const');

      const indexAst = new Parser().parse(new Tokenizer().tokenize('obj[key()] += 1'));
      const indexAssign = indexAst.body[0] as AssignNode;
      expect(indexAssign.op).toBe('+');
      expect(indexAssign.target.type).toBe('chainingCalls');
      expect(indexAssign.source.type).toBe('const');
      // the key expression `key()` lives in the final indexer node of the target
      const targetChain = indexAssign.target as ChainingCallsNode;
      const lastLink = targetChain.innerNodes[targetChain.innerNodes.length - 1] as ChainingObjectAccessNode;
      expect(lastLink.type).toBe('chainingObjectAccess');
      expect(lastLink.indexerBody.type).toBe('funcCall');
    });

    it('plain assignment still has no operator', () => {
      const ast = new Parser().parse(new Tokenizer().tokenize('x = 1'));
      const assign = ast.body[0] as AssignNode;
      expect(assign.op).toBeUndefined();
      expect(assign.target.type).toBe('getSingleVar');
    });
  });

  describe.each(MODES)('execution path: %s', (mode) => {
    describe('target is evaluated exactly once and written back to the same location', () => {
      it('variable target updates the same variable', async () => {
        const result = await run(mode, 'x = 5\nx += 2\nx');

        expect(result).toBe(7);
        expect(e.lastExecutionContext?.x).toBe(7);
      });

      it('variable target supports all four operators', async () => {
        expect(await run(mode, 'x = 10\nx += 2\nx')).toBe(12);
        expect(await run(mode, 'x = 10\nx -= 3\nx')).toBe(7);
        expect(await run(mode, 'x = 10\nx *= 2\nx')).toBe(20);
        expect(await run(mode, 'x = 10\nx /= 4\nx')).toBe(2.5);
      });

      it('property target calls the object provider once and mutates the original object', async () => {
        const cart = { count: 1 };
        let getCartCalls = 0;
        const scope = {
          getCart: (): { count: number } => {
            getCartCalls += 1;
            return cart;
          }
        };

        await run(mode, 'getCart().count += 1', scope);

        expect(getCartCalls).toBe(1);
        expect(cart.count).toBe(2);
        // the provider still hands out the very same object
        expect(scope.getCart()).toBe(cart);
      });

      it('property target writes back to the single object the provider returned', async () => {
        // The failure mode this guards against: a double-evaluated target that
        // reads from one fresh object and writes to another fresh object.
        const createdCarts: Array<{ count: number }> = [];
        let getCartCalls = 0;
        const scope = {
          getCart: (): { count: number } => {
            getCartCalls += 1;
            const cart = { count: 1 };
            createdCarts.push(cart);
            return cart;
          }
        };

        await run(mode, 'getCart().count += 1', scope);

        expect(getCartCalls).toBe(1);
        expect(createdCarts).toHaveLength(1);
        expect(createdCarts[0].count).toBe(2);
      });

      it('chained property target writes back to the original nested object', async () => {
        const leaf = { value: 1 };
        const root = { middle: { leaf } };

        await run(mode, 'root.middle.leaf.value += 4', { root });

        expect(leaf.value).toBe(5);
        expect(root.middle.leaf).toBe(leaf);
      });

      it('index target calls the key function once and writes the original container and key', async () => {
        const obj: Record<string, number> = { a: 1, b: 2 };
        const keyCalls: string[] = [];
        const scope = {
          obj,
          dynamicKey: (): string => {
            keyCalls.push('b');
            return 'b';
          }
        };

        await run(mode, 'obj[dynamicKey()] += 1', scope);

        expect(keyCalls).toEqual(['b']);
        expect(obj).toEqual({ a: 1, b: 3 });
      });

      it('numeric index on an array mutates the same array at the computed key', async () => {
        const arr = [1, 2, 3];
        let indexCalls = 0;
        const scope = {
          arr,
          index: (): number => {
            indexCalls += 1;
            return 2;
          }
        };
        const itemsRef = arr;

        await run(mode, 'arr[index()] += 5', scope);

        expect(indexCalls).toBe(1);
        expect(arr).toEqual([1, 2, 8]);
        expect(arr).toBe(itemsRef);
      });

      it('deep chain with an indexed segment resolves container and key only once', async () => {
        const leaf = { n: 1 };
        const holder: Record<string, { n: number }> = { k: leaf };
        const root = { holder };
        let keyCalls = 0;
        const scope = {
          root,
          key: (): string => {
            keyCalls += 1;
            return 'k';
          }
        };

        await run(mode, 'root.holder[key()].n += 3', scope);

        expect(keyCalls).toBe(1);
        expect(leaf.n).toBe(4);
        expect(root.holder.k).toBe(leaf);
      });

      it('all three target kinds in one script keep single-evaluation side effects', async () => {
        const cart = { count: 1, items: [10, 20, 30] };
        const itemsRef = cart.items;
        let getCartCalls = 0;
        let keyCalls = 0;
        const scope = {
          cart,
          getCart: (): typeof cart => {
            getCartCalls += 1;
            return cart;
          },
          key: (): number => {
            keyCalls += 1;
            return 1;
          }
        };
        const script = [
          'x = 5',
          'x += 2',
          'getCart().count += 1',
          'cart.items[key()] += 10',
          'x'
        ].join('\n');

        const result = await run(mode, script, scope);

        expect(result).toBe(7);
        expect(getCartCalls).toBe(1);
        expect(keyCalls).toBe(1);
        expect(cart.count).toBe(2);
        expect(cart.items).toEqual([10, 30, 30]);
        // no new array was created for the indexed write-back
        expect(cart.items).toBe(itemsRef);
      });

      it('all four operators work for property and index targets', async () => {
        const prop = { n: 10 };
        const arr = [10];
        const scope = { prop, arr };

        expect(await run(mode, 'prop.n += 2\nprop.n', scope)).toBe(12);
        expect(await run(mode, 'prop.n -= 3\nprop.n', scope)).toBe(9);
        expect(await run(mode, 'prop.n *= 2\nprop.n', scope)).toBe(18);
        expect(await run(mode, 'prop.n /= 3\nprop.n', scope)).toBe(6);

        expect(await run(mode, 'arr[0] += 1\narr[0]', scope)).toBe(11);
        expect(await run(mode, 'arr[0] -= 2\narr[0]', scope)).toBe(9);
        expect(await run(mode, 'arr[0] *= 3\narr[0]', scope)).toBe(27);
        expect(await run(mode, 'arr[0] /= 5\narr[0]', scope)).toBe(5.4);
      });
    });

    describe('failures never produce a partial write', () => {
      it('a throwing right-hand side for a variable target leaves the old value', async () => {
        const scope = {
          boom: (): never => {
            throw new Error('rhs-boom');
          }
        };

        await expectFailure(mode, 'x = 5\nx += boom()', scope, /rhs-boom/);

        expect(e.lastExecutionContext?.x).toBe(5);
      });

      it('a throwing right-hand side for a property target leaves the property unchanged', async () => {
        const cart = { count: 3 };
        const scope = {
          cart,
          boom: (): never => {
            throw new Error('rhs-boom');
          }
        };

        await expectFailure(mode, 'cart.count += boom()', scope, /rhs-boom/);

        expect(cart.count).toBe(3);
      });

      it('a throwing right-hand side for an index target leaves container and key unchanged', async () => {
        const box = { items: [10, 20] };
        let keyCalls = 0;
        const scope = {
          box,
          key: (): number => {
            keyCalls += 1;
            return 1;
          },
          boom: (): never => {
            throw new Error('rhs-boom');
          }
        };

        await expectFailure(mode, 'box.items[key()] += boom()', scope, /rhs-boom/);

        // the target key was resolved once while resolving the reference...
        expect(keyCalls).toBe(1);
        // ...and no write landed
        expect(box.items).toEqual([10, 20]);
      });

      it('an undefined right-hand variable propagates and does not update the target', async () => {
        await expectFailure(mode, 'x = 1\nx += missingName', {}, /'missingName' is not defined/);

        expect(e.lastExecutionContext?.x).toBe(1);
      });

      it('an undefined augmented target variable propagates without writing', async () => {
        await expectFailure(mode, 'x += 1', {}, /'x' is not defined/);
        expect(e.lastExecutionContext?.x).toBeUndefined();
      });

      it('a throwing old-value read on a property performs no setter write', async () => {
        let setCalls = 0;
        const target: Record<string, unknown> = {};
        Object.defineProperty(target, 'count', {
          enumerable: true,
          configurable: true,
          get(): number {
            throw new Error('read-boom');
          },
          set(value: unknown) {
            setCalls += 1;
            (this as Record<string, unknown>)._count = value;
          }
        });

        await expectFailure(mode, 'target.count += 1', { target }, /read-boom/);

        expect(setCalls).toBe(0);
      });

      it('a throwing old-value read on an index performs no proxy set', async () => {
        const arr = [1, 2, 3];
        let setTraps = 0;
        const proxy = new Proxy(arr, {
          get(t, prop, receiver): unknown {
            if (prop === '1') {
              throw new Error('index-read-boom');
            }
            return Reflect.get(t, prop, receiver);
          },
          set(t, prop, value, receiver): boolean {
            setTraps += 1;
            return Reflect.set(t, prop, value, receiver);
          }
        });
        let keyCalls = 0;
        const scope = {
          proxy,
          key: (): number => {
            keyCalls += 1;
            return 1;
          }
        };

        await expectFailure(mode, 'proxy[key()] += 1', scope, /index-read-boom/);

        expect(keyCalls).toBe(1);
        expect(setTraps).toBe(0);
        expect(arr).toEqual([1, 2, 3]);
      });

      it('an arithmetic failure while computing the new value leaves the target untouched', async () => {
        // `+=` on a value whose coercion throws fails at the operator stage;
        // the write must happen only after the new value is fully computed.
        const evil: Record<string, unknown> = {
          valueOf: (): never => {
            throw new Error('coerce-boom');
          }
        };
        const scope = { evil };

        await expectFailure(mode, 'evil += 1', scope, /coerce-boom/);

        expect(evil).toHaveProperty('valueOf');
        expect((evil as any)._written).toBeUndefined();
      });

      it('a script-native raising right-hand side propagates and leaves the target intact', async () => {
        const script = [
          'x = 5',
          'def boom():',
          "  raise ValueError('rhs-native-boom')",
          'x += boom()'
        ].join('\n');

        await expectFailure(mode, script, {}, /rhs-native-boom/);

        expect(e.lastExecutionContext?.x).toBe(5);
      });
    });

    describe('existing exception chains keep working', () => {
      it('finally runs after a failed augmented assignment and the target stays intact', async () => {
        const scope = {
          boom: (): never => {
            throw new Error('finally-boom');
          }
        };
        const script = [
          'x = 5',
          'done = False',
          'try:',
          '  x += boom()',
          'finally:',
          '  done = True'
        ].join('\n');

        await expectFailure(mode, script, scope, /finally-boom/);

        expect(e.lastExecutionContext?.x).toBe(5);
        expect(e.lastExecutionContext?.done).toBe(true);
      });

      it('a script-native raise inside finally still runs the finally block', async () => {
        const script = [
          'x = 5',
          'done = False',
          'def boom():',
          "  raise ValueError('finally-native-boom')",
          'try:',
          '  x += boom()',
          'finally:',
          '  done = True'
        ].join('\n');

        await expectFailure(mode, script, {}, /finally-native-boom/);

        expect(e.lastExecutionContext?.x).toBe(5);
        expect(e.lastExecutionContext?.done).toBe(true);
      });

      it('an except handler recovers after a failed augmented assignment and sees the old value', async () => {
        const scope = {
          boom: (): never => {
            throw new Error('caught-boom');
          }
        };
        const script = [
          'x = 5',
          'try:',
          '  x += boom()',
          'except:',
          '  recovered = x',
          'recovered'
        ].join('\n');

        const result = await run(mode, script, scope);

        expect(result).toBe(5);
        expect(e.lastExecutionContext?.x).toBe(5);
        expect(e.lastExecutionContext?.recovered).toBe(5);
      });

      it('a handled index failure can still be followed by a successful augmented assignment', async () => {
        const arr = [1, 2];
        const scope = {
          arr,
          boom: (): never => {
            throw new Error('chain-boom');
          }
        };
        const script = [
          'try:',
          '  arr[0] += boom()',
          'except:',
          '  recovered = True',
          'arr[1] += 10',
          'arr'
        ].join('\n');

        const result = await run(mode, script, scope);

        expect(result).toEqual([1, 12]);
        expect(arr).toEqual([1, 12]);
        expect(e.lastExecutionContext?.recovered).toBe(true);
      });
    });
  });

  it('eval and evaluate produce identical results and side-effect counts for the same scenario', async () => {
    const buildHarness = (): {
      cart: { count: number; items: number[] };
      counts: { getCart: number; key: number };
      scope: Record<string, unknown>;
    } => {
      const cart = { count: 1, items: [1, 2, 3] };
      const counts = { getCart: 0, key: 0 };
      const scope: Record<string, unknown> = {
        cart,
        getCart: (): typeof cart => {
          counts.getCart += 1;
          return cart;
        },
        key: (): number => {
          counts.key += 1;
          return 0;
        }
      };
      return { cart, counts, scope };
    };

    // The trailing expression reads the `cart` variable directly, so the only
    // provider/key calls are the ones made while resolving the augmented targets.
    const script = [
      'total = 10',
      'total += 5',
      'getCart().count += 2',
      'cart.items[key()] += 7',
      '[total, cart.count, cart.items]'
    ].join('\n');
    const expectedResult = [15, 3, [8, 2, 3]];

    // synchronous `eval` path
    const syncHarness = buildHarness();
    const syncInterpreter = Interpreter.create();
    const syncResult = syncInterpreter.eval(script, syncHarness.scope);
    expect(syncResult).toEqual(expectedResult);
    expect(syncHarness.cart).toEqual({ count: 3, items: [8, 2, 3] });
    expect(syncHarness.counts.getCart).toBe(1);
    expect(syncHarness.counts.key).toBe(1);

    // asynchronous `evaluate` path with a fresh interpreter and fresh scope
    const asyncHarness = buildHarness();
    const asyncInterpreter = Interpreter.create();
    const asyncResult = await asyncInterpreter.evaluate(script, asyncHarness.scope);
    expect(asyncResult).toEqual(expectedResult);
    expect(asyncHarness.cart).toEqual({ count: 3, items: [8, 2, 3] });
    expect(asyncHarness.counts.getCart).toBe(1);
    expect(asyncHarness.counts.key).toBe(1);
  });

  it('the exact prompt examples obj[key()] += 1 and getCart().count += 1 hold on both paths', async () => {
    const buildHarness = (): {
      obj: Record<string, number>;
      carts: Array<{ count: number }>;
      keyCalls: number;
      cartCalls: number;
      scope: Record<string, unknown>;
    } => {
      const obj: Record<string, number> = { a: 1 };
      const carts: Array<{ count: number }> = [];
      // The counters live on this object and are mutated by the injected
      // functions, so callers must read the same instance (no spread copy).
      const harness = { obj, carts, keyCalls: 0, cartCalls: 0 };
      const scope: Record<string, unknown> = {
        obj,
        key: (): string => {
          harness.keyCalls += 1;
          return 'a';
        },
        // returns a fresh object on every call: a double evaluation would
        // either call this twice or write to an object that is discarded.
        getCart: (): { count: number } => {
          harness.cartCalls += 1;
          const cart = { count: 1 };
          carts.push(cart);
          return cart;
        }
      };
      return Object.assign(harness, { scope });
    };

    const script = 'obj[key()] += 1\ngetCart().count += 1\nobj.a';

    const sync = buildHarness();
    expect(Interpreter.create().eval(script, sync.scope)).toBe(2);
    expect(sync.obj.a).toBe(2);
    expect(sync.keyCalls).toBe(1);
    expect(sync.cartCalls).toBe(1);
    expect(sync.carts).toHaveLength(1);
    expect(sync.carts[0].count).toBe(2);

    const asyncH = buildHarness();
    await expect(Interpreter.create().evaluate(script, asyncH.scope)).resolves.toBe(2);
    expect(asyncH.obj.a).toBe(2);
    expect(asyncH.keyCalls).toBe(1);
    expect(asyncH.cartCalls).toBe(1);
    expect(asyncH.carts).toHaveLength(1);
    expect(asyncH.carts[0].count).toBe(2);
  });
});
