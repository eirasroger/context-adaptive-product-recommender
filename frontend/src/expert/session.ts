const sessionKey = (set: string) => `expert-${set}-session`;

function read(key: string) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string | null) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    // Storage blocked: the session lasts as long as the tab.
  }
}

export const rememberedSession = (set: string) => read(sessionKey(set));
export const remember = (set: string, session: string) => write(sessionKey(set), session);
export const forget = (set: string) => write(sessionKey(set), null);
