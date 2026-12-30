// Monatliches Passwort vor allen Seiten. Neuer Monat: eine Zeile ergänzen,
// Prüfsumme mit: printf %s "passwort" | sha256sum  (Passwort nie hier hineinschreiben)
// Ohne Eintrag für den laufenden Monat gilt der letzte frühere weiter.
// Das ist ein Sichtschutz: Repository und Datendateien bleiben öffentlich lesbar.
(() => {
  const PASSWORDS = {
    '2027-01': '956c613887e69671b9042c72e03d6fe4d39acb1dcf161a3a26e483551a7b0c04'
  };
  const KEY = 'yolo_login';
  const root = document.documentElement;
  const parts = Object.fromEntries(new Intl.DateTimeFormat('en-US', {
    timeZone: 'Europe/Berlin', year: 'numeric', month: '2-digit'
  }).formatToParts(new Date()).map(part => [part.type, part.value]));
  const month = `${parts.year}-${parts.month}`;
  const active = Object.keys(PASSWORDS).filter(key => key <= month).sort().pop();
  const expected = active && PASSWORDS[active];
  let saved = null;
  try { saved = localStorage.getItem(KEY); } catch {}
  if (!expected || saved === expected) return;

  const style = document.createElement('style');
  style.textContent = `
    html.login-locked{overflow:hidden}
    html.login-locked body>*:not(#login){display:none!important}
    #login{position:fixed;inset:0;z-index:99999;display:grid;place-items:center;padding:24px;background:#0b0b0b;color:#eee}
    #login form{width:100%;max-width:320px;text-align:center}
    #login h1{font-size:26px;margin:0 0 6px;color:#eee}
    #login p{margin:0 0 24px;color:#a8a8a8;font-size:14px}
    #login input,#login button{box-sizing:border-box;width:100%;padding:12px;border-radius:8px;font:inherit;font-size:16px}
    #login input{background:#191919;color:#eee;border:1px solid #555;text-align:center}
    #login button{margin-top:10px;background:#eee;color:#111;border:0;font-weight:600;cursor:pointer}
    #login [role=alert]{min-height:20px;margin:12px 0 0;color:#ff9a9a}`;
  document.head.append(style);
  root.classList.add('login-locked');

  const show = () => {
    const login = document.createElement('div');
    login.id = 'login';
    login.innerHTML = `<form><h1>YOLO Dashboard</h1><p>Das Passwort steht im aktuellen Patreon-Post.</p>
      <input type="password" aria-label="Passwort" placeholder="Passwort" autocomplete="current-password" required>
      <button>Öffnen</button><p role="alert"></p></form>`;
    document.body.append(login);
    const input = login.querySelector('input');
    input.focus();
    login.querySelector('form').addEventListener('submit', async event => {
      event.preventDefault();
      const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(input.value.trim().toLowerCase()));
      const hash = [...new Uint8Array(bytes)].map(byte => byte.toString(16).padStart(2, '0')).join('');
      if (hash !== expected) {
        login.querySelector('[role=alert]').textContent = 'Falsches Passwort';
        input.select();
        return;
      }
      try { localStorage.setItem(KEY, hash); } catch {}
      login.remove();
      root.classList.remove('login-locked');
      dispatchEvent(new Event('resize'));
    });
  };
  if (document.body) show(); else addEventListener('DOMContentLoaded', show);
})();
