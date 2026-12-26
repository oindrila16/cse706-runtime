// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare var RuntimeExports: {
    /** @type {!Uint8Array} */
    HEAPU8: Uint8Array;
    /** @type {!Int32Array} */
    HEAP32: Int32Array;
};
interface WasmModule {
  _blur_scratch_bytes(_0: number): number;
  _blur_start(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number, _8: number, _9: number): number;
  _blur_finish(): void;
  _malloc(_0: number): number;
  _free(_0: number): void;
}

export type MainModule = WasmModule & typeof RuntimeExports;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;
