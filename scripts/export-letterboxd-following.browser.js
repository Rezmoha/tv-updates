/**
 * Letterboxd Following & Ratings Exporter v3 (Proven Plain /films/, Smart Non-Rater Skip, Logged-Out Safe)
 *
 * HOW TO RUN:
 *   1. Open an Incognito / Private window (NOT signed in to Letterboxd).
 *   2. Open: https://letterboxd.com/reza_mohammadi/following/
 *   3. Paste this script into DevTools Console (F12 -> Console) and press Enter.
 *   4. Leave the tab open (~8-12 min for all 62 users). Downloads `reza_mohammadi_following.json` when done.
 *
 * CONTROLS WHILE RUNNING:
 *   window.__lbxExport.stop()          -> Pause gracefully & download everything collected so far
 *   window.__lbxExport.download()      -> Download current progress JSON at any time
 *   window.__lbxExport.status()        -> Show progress stats
 *   window.__lbxExport.reset()         -> Clear v3 checkpoint and start fresh
 *   window.__lbxExport.resumeJson(obj) -> Seed progress from a previously downloaded partial JSON
 */
(async () => {
  'use strict';

  // ==================== USER CONFIGURATION ====================
  const CONFIG = {
    username: 'reza_mohammadi', // Your Letterboxd username
    allowLoggedIn: false,       // KEEP false: refuses to run if signed in so your account cookie is never sent
    maxUsers: null,             // null = ALL followed users
    maxPagesPerUser: 25,        // 25 pages * 72 = up to 1,800 films/user (100% of most users; 2026 back to ~2005+ for huge accounts)
    minRatedOnPage1: 10,        // If a user has >=40 films on p1 but <10 rated (like non-raters), stop after p1!
    includeUnrated: false,      // Keep JSON compact: store rated (and liked ❤️) films only
    delayMsMin: 850,            // Steady sequential pace (~1.05s/page, 3x faster than v1, zero parallel bursts)
    delayMsMax: 1250,
    userPauseMs: 1200,          // Short breather between users (1.2s - 1.8s)
    autoDownloadOnStop: true,   // Auto-download partial JSON if paused or rate-limited
  };
  // ============================================================

  const DB_NAME = 'lbx_following_exporter_db';
  const STORE_NAME = 'state';
  const STATE_KEY = `v3:${CONFIG.username.toLowerCase()}`;
  const V1_KEY = `v1:${CONFIG.username.toLowerCase()}`;
  const V2_KEY = `v2:${CONFIG.username.toLowerCase()}`;

  if (location.hostname !== 'letterboxd.com' && location.hostname !== 'www.letterboxd.com') {
    console.error('[lbx-export] Open https://letterboxd.com/' + CONFIG.username + '/following/ first.');
    return;
  }

  // ---- Safety Check: Refuse to run while signed in (protects your account!) ----
  function detectLoggedIn() {
    if (document.body && document.body.classList.contains('logged-in')) return true;
    if (document.body && document.body.classList.contains('logged-out')) return false;
    if (typeof document.cookie === 'string' && /(?:^|;\s*)letterboxd\.signed\.in\.as=/.test(document.cookie)) {
      return true;
    }
    if (document.querySelector('a[href="/sign-out/"], form[action*="sign-out"]')) {
      return true;
    }
    return false;
  }

  if (detectLoggedIn() && !CONFIG.allowLoggedIn) {
    console.error(
      '[lbx-export] STOPPED FOR ACCOUNT SAFETY: You are currently logged into Letterboxd.\n' +
      'Open an Incognito / Private window (NOT signed in), visit https://letterboxd.com/' +
      CONFIG.username + '/following/, and paste this script there.'
    );
    return;
  }

  // ---- Helpers ----
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const jitter = (lo, hi) => lo + Math.floor(Math.random() * Math.max(1, hi - lo));

  function parseCount(text) {
    if (!text) return null;
    const s = String(text).trim().replace(/,/g, '');
    const m = /^(\d+(?:\.\d+)?)\s*([kKmM])?/.exec(s);
    if (!m) {
      const d = s.replace(/[^\d]/g, '');
      return d ? parseInt(d, 10) : null;
    }
    let val = parseFloat(m[1]);
    if (m[2] && m[2].toLowerCase() === 'k') val *= 1000;
    if (m[2] && m[2].toLowerCase() === 'm') val *= 1000000;
    return Math.round(val);
  }

  function splitTitleYear(raw) {
    const clean = String(raw || '').replace(/\s+/g, ' ').trim();
    if (!clean) return { title: '', year: undefined };
    const m = /^(.*?)\s*\(((?:18|19|20)\d{2})\)\s*$/.exec(clean);
    if (m) return { title: m[1].trim(), year: parseInt(m[2], 10) };
    return { title: clean, year: undefined };
  }

  function isChallengeHtml(html) {
    if (!html) return false;
    if (html.includes('__cf_chl_') || html.includes('challenge-platform') || /<title>\s*Just a moment/i.test(html)) {
      return true;
    }
    // Only treat cf-turnstile as a block if the response has no real Letterboxd page content
    if (html.includes('cf-turnstile') && !html.includes('griditem') && !html.includes('poster-container') && !html.includes('member-table')) {
      return true;
    }
    return false;
  }

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m > 0 ? `${m}m ${r}s` : `${r}s`;
  }

  // ---- IndexedDB Checkpoint Storage ----
  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) db.createObjectStore(STORE_NAME);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function idbGet(key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  }

  async function idbSet(key, val) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(val, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function idbDelete(key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  // ---- HTML Parsers ----
  function parseFollowingDoc(doc) {
    const people = [];
    const seen = new Set();

    const rows = Array.from(doc.querySelectorAll('table.member-table tr'));
    const containers = rows.length
      ? rows
      : Array.from(doc.querySelectorAll('div.person-summary, td.table-person'));

    for (const row of containers) {
      const summary = row.matches && row.matches('div.person-summary')
        ? row
        : row.querySelector('div.person-summary') || row;
      const avatarLink = summary.querySelector('a.avatar[href]');
      const nameLink = summary.querySelector('a.name[href]');
      const linkEl = avatarLink || nameLink;
      if (!linkEl) continue;

      const href = linkEl.getAttribute('href') || '';
      const seg = href.replace(/^https?:\/\/[^/]+/, '').replace(/^\/+|\/+$/g, '').split('/')[0];
      if (!seg || seen.has(seg.toLowerCase())) continue;
      if (['films', 'lists', 'members', 'journal', 'film', 'about', 'pro', 'sign-in'].includes(seg.toLowerCase())) {
        continue;
      }

      seen.add(seg.toLowerCase());
      const img = avatarLink ? avatarLink.querySelector('img[alt]') : null;
      const name = (nameLink && nameLink.textContent.trim()) || (img && img.getAttribute('alt')) || seg;
      const watchedCell = row.querySelector ? row.querySelector('td.col-watched') : null;
      const watchedTotal = watchedCell ? parseCount(watchedCell.textContent) : null;

      people.push({ username: seg, name, watchedTotal });
    }

    const nextLink = doc.querySelector('.paginate-nextprev a.next[href], a.next[href]');
    const nextHref = nextLink ? nextLink.getAttribute('href') : null;
    return { people, nextHref };
  }

  function extractRatingFromContainer(container) {
    const ownerAttr = container.getAttribute('data-owner-rating');
    if (ownerAttr && /^\d+$/.test(ownerAttr.trim())) {
      const v = parseInt(ownerAttr.trim(), 10);
      if (v >= 1 && v <= 10) return v / 2;
    }

    const viewing = container.querySelector('p.poster-viewingdata') || container;
    const spans = viewing.querySelectorAll('span');
    for (const sp of spans) {
      const cls = sp.className || '';
      const m1 = /\brated-(\d+)\b/.exec(cls);
      if (m1) {
        const v = parseInt(m1[1], 10);
        if (v >= 1 && v <= 10) return v / 2;
      }
      const m2 = /\brating-(?:color-)?(\d+)\b/.exec(cls);
      if (m2) {
        const v = parseInt(m2[1], 10);
        if (v >= 1 && v <= 10) return v / 2;
      }
      const txt = sp.textContent || '';
      if (txt.includes('★') || txt.includes('½')) {
        const full = (txt.match(/★/g) || []).length;
        const half = txt.includes('½') ? 0.5 : 0;
        const total = full + half;
        if (total >= 0.5 && total <= 5.0) return total;
      }
    }
    return null;
  }

  function extractLikedFromContainer(container) {
    const viewing = container.querySelector('p.poster-viewingdata') || container;
    const els = viewing.querySelectorAll('span, a');
    for (const el of els) {
      const cls = (el.className || '').toLowerCase();
      if (/\b(?:like|liked|icon-liked|liked-micro)\b/.test(cls) && !cls.includes('unlike')) {
        return true;
      }
    }
    return false;
  }

  function parseUserFilmsDoc(doc) {
    let containers = Array.from(doc.querySelectorAll('li.griditem'));
    if (!containers.length) containers = Array.from(doc.querySelectorAll('li.poster-container'));
    if (!containers.length) containers = Array.from(doc.querySelectorAll('li.posteritem'));
    if (!containers.length) containers = Array.from(doc.querySelectorAll('li[data-film-id]'));

    const films = [];
    let ratedCount = 0;

    for (const container of containers) {
      const dataDiv =
        container.querySelector('div.react-component') ||
        container.querySelector('div[data-component-class="LazyPoster"]') ||
        container.querySelector('[data-item-slug], [data-film-slug]') ||
        container;

      let slug =
        dataDiv.getAttribute('data-item-slug') ||
        dataDiv.getAttribute('data-film-slug') ||
        container.getAttribute('data-item-slug') ||
        container.getAttribute('data-film-slug') ||
        '';

      if (!slug) {
        const tLink =
          dataDiv.getAttribute('data-target-link') ||
          container.getAttribute('data-target-link') ||
          (container.querySelector('a[href*="/film/"]') && container.querySelector('a[href*="/film/"]').getAttribute('href')) ||
          '';
        const lm = /\/film\/([^/"'?#]+)/i.exec(tLink);
        if (lm) slug = lm[1];
      }

      const rawName =
        dataDiv.getAttribute('data-item-full-display-name') ||
        dataDiv.getAttribute('data-item-name') ||
        dataDiv.getAttribute('data-film-name') ||
        container.getAttribute('data-item-name') ||
        (container.querySelector('img[alt]') && container.querySelector('img[alt]').getAttribute('alt')) ||
        '';

      const parsed = splitTitleYear(rawName);
      let year = parsed.year;
      if (!year) {
        const yrAttr =
          dataDiv.getAttribute('data-film-release-year') ||
          container.getAttribute('data-film-release-year') ||
          '';
        if (/^(?:18|19|20)\d{2}$/.test(yrAttr.trim())) year = parseInt(yrAttr.trim(), 10);
      }

      const title = parsed.title || (slug ? slug.replace(/-/g, ' ') : '');
      if (!title && !slug) continue;

      const rating = extractRatingFromContainer(container);
      const liked = extractLikedFromContainer(container);
      if (rating !== null) ratedCount++;

      const entry = { t: title };
      if (year) entry.y = year;
      if (slug) entry.s = slug;
      if (rating !== null) entry.r = rating;
      if (liked) entry.l = 1;
      films.push(entry);
    }

    const nextLink = doc.querySelector('.paginate-nextprev a.next[href], a.next[href]');
    const nextHref = nextLink ? nextLink.getAttribute('href') : null;
    return { films, ratedCount, nextHref, containerCount: containers.length };
  }

  // ---- Polite Same-Origin Fetcher (Stops Immediately on 403 / 429 / Challenge) ----
  const parser = new DOMParser();

  async function politeFetchDoc(pathOrUrl) {
    const url = pathOrUrl.startsWith('http')
      ? pathOrUrl
      : new URL(pathOrUrl, location.origin).toString();

    const res = await fetch(url, {
      method: 'GET',
      credentials: 'same-origin',
      headers: { Accept: 'text/html,application/xhtml+xml' },
    });

    if (res.status === 404) {
      return { status: 404, doc: null, blocked: false };
    }
    if (res.status === 403 || res.status === 429 || res.status === 503) {
      return { status: res.status, doc: null, blocked: true, reason: `HTTP ${res.status}` };
    }
    if (!res.ok) {
      return { status: res.status, doc: null, blocked: true, reason: `HTTP ${res.status}` };
    }

    const html = await res.text();
    if (isChallengeHtml(html)) {
      return { status: res.status, doc: null, blocked: true, reason: 'Cloudflare challenge page detected' };
    }
    return { status: res.status, doc: parser.parseFromString(html, 'text/html'), blocked: false };
  }

  // ---- State & Controls (reuses following list + complete users from v1/v2!) ----
  let stopRequested = false;
  let state = await idbGet(STATE_KEY);
  if (!state) {
    const v1 = await idbGet(V1_KEY);
    const v2 = await idbGet(V2_KEY);
    const cachedFollowing =
      (v2 && Array.isArray(v2.following) && v2.following.length && v2.following) ||
      (v1 && Array.isArray(v1.following) && v1.following.length && v1.following) ||
      null;
    const reusedUsers = {};
    if (v1 && v1.usersByName) {
      for (const [uname, rec] of Object.entries(v1.usersByName)) {
        if (rec && !rec.truncated && Array.isArray(rec.films)) {
          reusedUsers[uname] = {
            ...rec,
            films: CONFIG.includeUnrated ? rec.films : rec.films.filter((f) => typeof f.r === 'number' || f.l === 1),
          };
        }
      }
    }
    state = {
      version: 3,
      sourceUser: CONFIG.username,
      startedAt: new Date().toISOString(),
      following: cachedFollowing,
      usersByName: reusedUsers,
    };
  }

  function buildExportPayload() {
    const following = state.following || [];
    const users = [];
    let totalFilms = 0;
    let totalRated = 0;
    for (const f of following) {
      const rec = state.usersByName[f.username];
      if (!rec) continue;
      users.push(rec);
      if (Array.isArray(rec.films)) {
        totalFilms += rec.films.length;
        for (const fl of rec.films) if (typeof fl.r === 'number') totalRated++;
      }
    }
    return {
      version: 3,
      sourceUser: CONFIG.username,
      generatedAt: new Date().toISOString(),
      followingCount: following.length,
      completedUsers: users.length,
      totalFilms,
      totalRated,
      users,
    };
  }

  function downloadJson(suffix = '') {
    const payload = buildExportPayload();
    const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${CONFIG.username}_following${suffix}.json`;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 1000);
    console.log(
      `[lbx-export] Downloaded ${a.download} ` +
      `(${payload.completedUsers}/${payload.followingCount} users, ${payload.totalRated} rated / ${payload.totalFilms} saved films, ` +
      `${(blob.size / 1024).toFixed(1)} KB)`
    );
    return payload;
  }

  window.__lbxExport = {
    stop() {
      stopRequested = true;
      console.warn('[lbx-export] Stop requested — finishing current request and saving progress...');
    },
    download: () => downloadJson(),
    status() {
      const p = buildExportPayload();
      console.log(
        `[lbx-export] Progress: ${p.completedUsers}/${p.followingCount} users | ` +
        `${p.totalRated} rated / ${p.totalFilms} saved films`
      );
      return p;
    },
    async reset() {
      await idbDelete(STATE_KEY);
      console.log('[lbx-export] Saved v3 checkpoint cleared. Re-run script to start fresh.');
    },
    async resumeJson(prevPayload) {
      if (!prevPayload || !Array.isArray(prevPayload.users)) {
        console.error('[lbx-export] Pass a previously downloaded JSON object to resumeJson(obj).');
        return;
      }
      for (const u of prevPayload.users) {
        if (u && u.username) state.usersByName[u.username] = u;
      }
      await idbSet(STATE_KEY, state);
      console.log(`[lbx-export] Imported ${prevPayload.users.length} completed users into v3 checkpoint.`);
    },
  };

  // ---- Step 1: Collect Following List (reuses cached list if already fetched) ----
  if (!state.following || !state.following.length) {
    console.log(`[lbx-export] Step 1/2: Reading following list for @${CONFIG.username}...`);
    const allFollowing = [];
    const seenUsers = new Set();

    const onFollowingPage1 =
      location.pathname.replace(/\/+$/, '').toLowerCase() === `/${CONFIG.username.toLowerCase()}/following`;

    let nextPath = `/${encodeURIComponent(CONFIG.username)}/following/`;
    let fPage = 1;

    while (nextPath && !stopRequested) {
      let doc = null;
      if (fPage === 1 && onFollowingPage1) {
        doc = document;
      } else {
        await sleep(jitter(CONFIG.delayMsMin, CONFIG.delayMsMax));
        const res = await politeFetchDoc(nextPath);
        if (res.blocked) {
          console.error(`[lbx-export] Stopped cleanly on following page ${fPage}: ${res.reason}`);
          return;
        }
        doc = res.doc;
      }

      if (!doc) break;
      const { people, nextHref } = parseFollowingDoc(doc);
      for (const p of people) {
        if (!seenUsers.has(p.username.toLowerCase())) {
          seenUsers.add(p.username.toLowerCase());
          allFollowing.push(p);
        }
      }
      console.log(`  following page ${fPage}: +${people.length} accounts (total ${allFollowing.length})`);
      nextPath = nextHref;
      fPage++;
      if (fPage > 200) break;
    }

    if (!allFollowing.length) {
      console.error('[lbx-export] Found 0 followed accounts. Open https://letterboxd.com/' + CONFIG.username + '/following/');
      return;
    }

    state.following = allFollowing;
    await idbSet(STATE_KEY, state);
  } else {
    console.log(
      `[lbx-export] Following list ready (${state.following.length} accounts; ` +
      `${Object.keys(state.usersByName).length} already completed).`
    );
  }

  const targetList = CONFIG.maxUsers ? state.following.slice(0, CONFIG.maxUsers) : state.following;
  const remaining = targetList.filter((u) => !state.usersByName[u.username]);

  console.log(
    `[lbx-export] Step 2/2: Fetching ${remaining.length}/${targetList.length} users via plain /films/ ` +
    `(sequential ~1s/page, max=${CONFIG.maxPagesPerUser}p/user, auto-skips non-raters after p1). ` +
    `Run window.__lbxExport.stop() anytime to pause & download.`
  );

  // ---- Step 2: Sequential Plain /films/ Fetch + Smart Non-Rater Skip ----
  const runStartMs = Date.now();
  let totalPagesFetched = 0;

  for (let i = 0; i < remaining.length; i++) {
    if (stopRequested) break;
    const person = remaining[i];

    if (person.watchedTotal === 0) {
      state.usersByName[person.username] = {
        username: person.username, name: person.name, watchedTotal: 0,
        pagesFetched: 0, truncated: false, films: [],
      };
      await idbSet(STATE_KEY, state);
      continue;
    }

    const userFilms = [];
    const seenSlugs = new Set();
    let nextPath = `/${encodeURIComponent(person.username)}/films/`;
    let page = 1;
    let blockedReason = null;
    let skippedReason = null;
    let truncated = false;
    let lowRaterStopped = false;

    while (nextPath && page <= CONFIG.maxPagesPerUser) {
      if (stopRequested) break;
      await sleep(jitter(CONFIG.delayMsMin, CONFIG.delayMsMax));

      const res = await politeFetchDoc(nextPath);
      totalPagesFetched++;

      if (res.status === 404) {
        skippedReason = 'http_404';
        break;
      }
      if (res.blocked) {
        blockedReason = res.reason;
        break;
      }
      if (!res.doc) break;

      const { films, ratedCount, nextHref } = parseUserFilmsDoc(res.doc);
      for (const fl of films) {
        if (!CONFIG.includeUnrated && typeof fl.r !== 'number' && fl.l !== 1) continue;
        const key = (fl.s || `${fl.t}:${fl.y || ''}`).toLowerCase();
        if (seenSlugs.has(key)) continue;
        seenSlugs.add(key);
        userFilms.push(fl);
      }

      // Smart Non-Rater Skip: if page 1 has >=40 films yet <10 rated (e.g. @nima8s8), don't waste 24 pages!
      if (page === 1 && films.length >= 40 && ratedCount < CONFIG.minRatedOnPage1) {
        lowRaterStopped = true;
        break;
      }

      if (!nextHref || films.length === 0) {
        nextPath = null;
        break;
      }
      if (page >= CONFIG.maxPagesPerUser) {
        truncated = true;
        break;
      }
      nextPath = nextHref;
      page++;
    }

    if (blockedReason) {
      console.error(
        `[lbx-export] STOPPED IMMEDIATELY on @${person.username} p${page} (${blockedReason}).\n` +
        'All previously completed users are safely saved in IndexedDB. Wait a few minutes and paste again to resume!'
      );
      if (CONFIG.autoDownloadOnStop) downloadJson('_partial');
      return;
    }

    if (stopRequested) {
      console.warn(`[lbx-export] Paused before finishing @${person.username}. Progress saved.`);
      if (CONFIG.autoDownloadOnStop) downloadJson('_partial');
      return;
    }

    const ratedCnt = userFilms.filter((f) => typeof f.r === 'number').length;
    state.usersByName[person.username] = {
      username: person.username,
      name: person.name,
      watchedTotal: person.watchedTotal,
      pagesFetched: skippedReason ? 0 : page,
      truncated,
      ...(lowRaterStopped ? { lowRaterSkipped: true } : {}),
      ...(skippedReason ? { skipped: skippedReason } : {}),
      films: userFilms,
    };
    await idbSet(STATE_KEY, state);

    const doneNow = i + 1;
    const elapsedSec = (Date.now() - runStartMs) / 1000;
    const etaSec = doneNow > 0 ? (elapsedSec / doneNow) * (remaining.length - doneNow) : 0;
    const doneTotal = Object.keys(state.usersByName).length;

    const note = lowRaterStopped
      ? 'low-rater skipped after p1'
      : `${page}p${truncated ? ', capped' : ''}`;

    console.log(
      `[lbx-export] [${doneTotal}/${targetList.length}] @${person.username}: ` +
      `${ratedCnt} rated (of ${person.watchedTotal ?? '?'} watched, ${note}) ` +
      `| elapsed ${fmtDur(elapsedSec)}, ETA ~${fmtDur(etaSec)}`
    );

    if (i < remaining.length - 1 && !stopRequested) {
      await sleep(jitter(CONFIG.userPauseMs, CONFIG.userPauseMs + 600));
    }
  }

  const totalSec = (Date.now() - runStartMs) / 1000;
  console.log(`[lbx-export] Done in ${fmtDur(totalSec)} (${totalPagesFetched} pages total)! Downloading final JSON...`);
  downloadJson();
})();
