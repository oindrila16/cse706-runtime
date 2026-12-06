// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare var RuntimeExports: {
    /** @type {!Float32Array} */
    HEAPF32: Float32Array;
    /** @type {!Int32Array} */
    HEAP32: Int32Array;
};
interface WasmModule {
  _matmul(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): void;
  _matmul_start(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number): number;
  _matmul_finish(): void;
  _malloc(_0: number): number;
  _free(_0: number): void;
}

export type MainModule = WasmModule & typeof RuntimeExports;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;
