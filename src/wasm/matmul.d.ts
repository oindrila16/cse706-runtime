// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare var RuntimeExports: {
    /** @type {!Float32Array} */
    HEAPF32: Float32Array;
};
interface WasmModule {
  _matmul(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number): void;
  _malloc(_0: number): number;
  _free(_0: number): void;
}

export type MainModule = WasmModule & typeof RuntimeExports;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;
