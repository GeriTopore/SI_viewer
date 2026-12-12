import { create } from "zustand";
import { api, type AppSettings, type SettingsInfo } from "../api/client";

export const GB = 1024 ** 3;
/** Bytes as GB, as they are written in the window and the plugins' warnings. */
export const gb = (bytes: number) => {
  const v = bytes / GB;
  return `${v >= 100 ? v.toFixed(0) : v >= 10 ? +v.toFixed(1) : +v.toFixed(2)} GB`;
};

interface SettingsState {
  info: SettingsInfo | null;
  open: boolean;
  error: string | null;
  /** The size (bytes) of the result the process shown would make, if it is a simulation. */
  resultSize: number | null;
  load: () => Promise<void>;
  setOpen: (open: boolean) => void;
  /** Shown at once; saved when the slider rests. */
  change: (patch: Partial<AppSettings>) => void;
  reset: () => Promise<void>;
}

const SAVE_DELAY_MS = 250;
let pending: Partial<AppSettings> = {};
let timer: number | undefined;

export const useSettings = create<SettingsState>((set, get) => {
  /** Take the server's answer, keeping what was changed since it was asked. */
  const take = async (call: () => Promise<SettingsInfo>) => {
    try {
      const info = await call();
      set({ info: { ...info, values: { ...info.values, ...pending } }, error: null });
    } catch (e) {
      set({ error: (e as Error).message });
    }
  };
  return {
    info: null,
    open: false,
    error: null,
    resultSize: null,
    load: () => take(api.settings),
    setOpen: (open) => {
      set({ open });
      if (open) void get().load();
    },
    change: (patch) => {
      const { info } = get();
      if (!info) return;
      pending = { ...pending, ...patch };
      set({ info: { ...info, values: { ...info.values, ...patch } } });
      window.clearTimeout(timer);
      timer = window.setTimeout(async () => {
        const sent = pending;
        pending = {};
        await take(() => api.changeSettings(sent));
        // Not saved: the values in use again, under the message.
        const { error } = get();
        if (error) {
          await get().load();
          set({ error });
        }
      }, SAVE_DELAY_MS);
    },
    reset: async () => {
      window.clearTimeout(timer);
      pending = {};
      await take(api.resetSettings);
    },
  };
});
