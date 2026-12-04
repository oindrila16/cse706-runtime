// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare var RuntimeExports: {
    /** @type {!Float32Array} */
    HEAPF32: Float32Array;
};
interface WasmModule {
  _add_arrays(_0: number, _1: number, _2: number, _3: number): void;
  _parallel_sum(_0: number, _1: number): number;
  _malloc(_0: number): number;
  _free(_0: number): void;
}

export type MainModule = WasmModule & typeof RuntimeExports;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;
