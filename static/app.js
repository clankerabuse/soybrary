/* ─── DOM refs ────────────────────────────────────────────────────────────────── */
const grid           = document.getElementById('grid');
const searchInput    = document.getElementById('search');
const searchClear    = document.getElementById('search-clear');
const autocomplete   = document.getElementById('autocomplete');
const modal          = document.getElementById('modal');
const modalImg       = document.getElementById('modal-img');
const modalMeta      = document.getElementById('modal-meta');
const modalIdBadge   = document.getElementById('modal-id-badge');
const modalOpenLink  = document.getElementById('modal-open-link');
const statsEl        = document.getElementById('stats');
const paginationEl   = document.getElementById('pagination');
const pageJumpEl     = document.getElementById('page-jump');
const pageJumpForm   = document.getElementById('page-jump-form');
const pageJumpInput  = document.getElementById('page-jump-input');
const pageJumpHint   = document.getElementById('page-jump-hint');
const scrapeBtn      = document.getElementById('scrape-btn');
const scrapeBtnLabel = scrapeBtn.querySelector('.btn-label');
const scrapeBtnIconPlay = scrapeBtn.querySelector('.btn-icon-play');
const scrapeBtnIconStop = scrapeBtn.querySelector('.btn-icon-stop');
const consoleToggle  = document.getElementById('console-toggle');
const scrapeConsole  = document.getElementById('scrape-console');
const consoleOutput  = document.getElementById('console-output');
const consoleClear   = document.getElementById('console-clear');
const consoleClose   = document.getElementById('console-close');
const consoleDot     = scrapeConsole.querySelector('.console-dot');
const loadingIndicator = document.getElementById('loading-indicator');
const emptyState     = document.getElementById('empty-state');
const toastContainer = document.getElementById('toast-container');
const backfillPrompt = document.getElementById('backfill-prompt');
const backfillMessage = document.getElementById('backfill-message');
const backfillYes = document.getElementById('backfill-yes');
const backfillNo = document.getElementById('backfill-no');
const backfillBackdrop = document.getElementById('backfill-backdrop');

/* ─── State ───────────────────────────────────────────────────────────────────── */
let currentPage  = 1;
let currentQuery = '';
let totalPages   = 1;
let totalPosts   = 0;
let isLoading    = false;
let maxId        = 0;
let isScraping   = false;
let selectedIndex = -1;
let autocompleteAbortController = null;
let autocompleteRequestId = 0;
let countRequestId = 0;
let countRefreshTimer = null;

const LIMIT = 50;

// Load animated originals only near the viewport.
const previewPosts = new WeakMap();
const mediaFormats = new Map();
let mediaPage = 0;
let modalMediaRequest = 0;

function declaredKind(post) {
    const ext = (post.extension || '').toLowerCase();
    const mime = (post.mime_type || '').toLowerCase();
    if (ext === 'gif' || mime === 'image/gif') return 'gif';
    return post.is_video || mime.startsWith('video/') ? 'video' : 'image';
}

async function resolveMedia(post) {
    const kind = declaredKind(post);
    if (kind === 'image') return { kind, url: post.image_url };
    if (mediaFormats.has(post.id)) return mediaFormats.get(post.id);
    const page = mediaPage;
    const task = (async () => {
        let actual = kind;
        try {
            // Some downloads have a video extension but contain GIF data.
            const res = await fetch(post.image_url, { headers: { Range: 'bytes=0-15' } });
            if (!res.ok) throw new Error('Media inspection failed');
            const reader = res.body.getReader();
            const { value } = await reader.read();
            await reader.cancel();
            const head = value || new Uint8Array();
            const text = String.fromCharCode(...head.slice(0, 12));
            if (text.startsWith('GIF87a') || text.startsWith('GIF89a')) actual = 'gif';
            else if (head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) actual = 'video';
            else if (text.slice(4, 8) === 'ftyp') actual = 'video';
            else if (text.startsWith('\x89PNG') || (head[0] === 0xff && head[1] === 0xd8)) actual = 'image';

            if (actual === 'gif' && !/\.gif(?:$|\?)/i.test(post.image_url)) {
                // Give the decoder the correct MIME type for mislabeled files.
                const full = await fetch(post.image_url);
                if (!full.ok) throw new Error('GIF load failed');
                const blob = new Blob([await full.arrayBuffer()], { type: 'image/gif' });
                const url = URL.createObjectURL(blob);
                if (page !== mediaPage) { URL.revokeObjectURL(url); return { kind: actual, url: post.image_url }; }
                return { kind: actual, url };
            }
        } catch (error) {
            console.warn('Could not inspect media', post.id, error);
        }
        return { kind: actual, url: post.image_url };
    })();
    mediaFormats.set(post.id, task);
    return task;
}

function clearMediaFormats() {
    ++mediaPage;
    for (const task of mediaFormats.values()) {
        task.then(({ url }) => { if (url.startsWith('blob:')) URL.revokeObjectURL(url); });
    }
    mediaFormats.clear();
}

const previewObserver = new IntersectionObserver(
    (entries) => {
        for (const entry of entries) {
            if (entry.isIntersecting) {
                activatePreview(entry.target);
                previewObserver.unobserve(entry.target);
            }
        }
    },
    { threshold: 0.15, rootMargin: '200px' }
);

async function activatePreview(wrap) {
    const post = previewPosts.get(wrap);
    if (!post) return;
    const media = await resolveMedia(post);
    if (!wrap.isConnected) return;
    const img = wrap.querySelector('img');
    if (media.kind === 'gif') {
        wrap.querySelector('.preview-play')?.remove();
        wrap.querySelector('.preview-fallback')?.remove();
        img.style.display = '';
        img.src = media.url;
    } else if (media.kind === 'video' && !wrap.querySelector('.preview-play')) {
        const badge = document.createElement('span');
        badge.className = 'preview-play';
        badge.textContent = '▶';
        badge.setAttribute('aria-hidden', 'true');
        wrap.appendChild(badge);
    }
}

/* ─── Toast ───────────────────────────────────────────────────────────────────── */
function showToast(message, type = 'info', duration = 4000) {
    const t = document.createElement('div');
    t.className = `toast ${type}`;
    t.innerHTML = `<span class="toast-dot"></span><span>${escapeHtml(message)}</span>`;
    toastContainer.appendChild(t);

    setTimeout(() => {
        t.classList.add('leaving');
        t.addEventListener('animationend', () => t.remove(), { once: true });
    }, duration);
}

/* ─── Skeleton ────────────────────────────────────────────────────────────────── */
function showSkeletons(count = 20) {
    for (let i = 0; i < count; i++) {
        const div = document.createElement('div');
        div.className = 'skeleton-item';
        // Vary heights for visual rhythm
        const h = 100 + Math.floor(Math.random() * 140);
        div.innerHTML = `<div class="skeleton-inner" style="height:${h}px"></div>`;
        grid.appendChild(div);
    }
}

function clearSkeletons() {
    grid.querySelectorAll('.skeleton-item').forEach(el => el.remove());
}

/* ─── Helpers ────────────────────────────────────────────────────────────────── */
function absUrl(path) {
    return new URL(path, window.location.origin).href;
}

function fileTypeLabel(extension) {
    const ext = (extension || '').toLowerCase();
    const map = {
        swf: 'Flash (SWF)',
        cbz: 'Comic (CBZ)',
        cbr: 'Comic (CBR)',
        mp3: 'Audio (MP3)',
        wav: 'Audio (WAV)',
        ogg: 'Audio (OGG)',
        pdf: 'PDF',
    };
    return map[ext] || (ext ? `.${ext} file` : 'No preview');
}

/* ─── Grid items ─────────────────────────────────────────────────────────────── */
function getPreviewAspectRatio(post) {
    const w = Number(post.width);
    const h = Number(post.height);
    if (w > 0 && h > 0) return w / h;
    return 1;
}

function markMediaLoaded(mediaEl) {
    mediaEl.classList.add('loaded');
    mediaEl.closest('.masonry-media-wrap')?.classList.add('loaded');
}

function bindMediaLoaded(mediaEl) {
    const onReady = () => markMediaLoaded(mediaEl);
    if (mediaEl.tagName === 'IMG') {
        mediaEl.addEventListener('load', onReady);
        if (mediaEl.complete) onReady();
    } else {
        mediaEl.addEventListener('loadedmetadata', onReady);
        if (mediaEl.readyState >= 1) onReady();
    }
}

function createMediaWrap(post) {
    const wrap = document.createElement('div');
    wrap.className = 'masonry-media-wrap';
    wrap.style.aspectRatio = String(getPreviewAspectRatio(post));
    return wrap;
}

function removeFailedItem(div, mediaEl) {
    if (mediaEl) previewObserver.unobserve(mediaEl);
    div.remove();
}

function createGridImage(post) {
    const img = document.createElement('img');
    img.className = 'masonry-media';
    img.loading = 'lazy';
    img.decoding = 'async';
    img.src = post.thumbnail_url;
    img.alt = post.tags || '';
    bindMediaLoaded(img);
    return img;
}

function createItem(post) {
    const div = document.createElement('div');
    div.className = 'masonry-item';
    div.dataset.id = post.id;
    div.tabIndex = 0;
    div.setAttribute('role', 'button');
    div.setAttribute('aria-label', 'Open post ' + post.id);
    const wrap = createMediaWrap(post);
    const img = createGridImage(post);
    const kind = declaredKind(post);

    img.addEventListener('error', () => {
        if (kind === 'image') {
            removeFailedItem(div);
        } else if (img.src !== absUrl(post.thumbnail_url)) {
            img.src = post.thumbnail_url;
        } else {
            img.style.display = 'none';
            wrap.classList.add('loaded');
            const fallback = document.createElement('span');
            fallback.className = 'preview-fallback';
            fallback.textContent = 'Preview unavailable';
            wrap.appendChild(fallback);
        }
    });
    wrap.appendChild(img);
    if (kind !== 'image') {
        previewPosts.set(wrap, post);
        previewObserver.observe(wrap);
        if (kind === 'video') {
            const badge = document.createElement('span');
            badge.className = 'preview-play';
            badge.textContent = '▶';
            badge.setAttribute('aria-hidden', 'true');
            wrap.appendChild(badge);
        }
    }
    div.appendChild(wrap);
    div.addEventListener('click', () => openModal(post));
    div.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            openModal(post);
        }
    });
    return div;
}

/* ─── Post loading ────────────────────────────────────────────────────────────── */
function getPageNumbers(current, total) {
    if (total <= 7) {
        return Array.from({ length: total }, (_, i) => i + 1);
    }

    const pages = new Set([1, total, current, current - 1, current + 1]);
    if (current <= 3) {
        pages.add(2);
        pages.add(3);
    }
    if (current >= total - 2) {
        pages.add(total - 1);
        pages.add(total - 2);
    }

    const sorted = [...pages].filter(p => p >= 1 && p <= total).sort((a, b) => a - b);
    const result = [];
    for (let i = 0; i < sorted.length; i++) {
        if (i > 0 && sorted[i] - sorted[i - 1] > 1) result.push('…');
        result.push(sorted[i]);
    }
    return result;
}

function openPageJump() {
    pageJumpInput.min = '1';
    pageJumpInput.max = String(totalPages);
    pageJumpInput.value = String(currentPage);
    pageJumpHint.textContent = `of ${totalPages.toLocaleString()}`;
    pageJumpEl.classList.remove('hidden');
    pageJumpInput.focus();
    pageJumpInput.select();
}

function closePageJump() {
    pageJumpEl.classList.add('hidden');
}

function submitPageJump() {
    const page = parseInt(pageJumpInput.value, 10);
    if (Number.isNaN(page) || page < 1 || page > totalPages) {
        showToast(`Enter a page between 1 and ${totalPages.toLocaleString()}`, 'error');
        pageJumpInput.focus();
        return;
    }
    closePageJump();
    if (page !== currentPage) loadPosts(page);
}

function renderPagination() {
    if (totalPages <= 1) {
        paginationEl.classList.add('hidden');
        paginationEl.innerHTML = '';
        return;
    }

    const items = getPageNumbers(currentPage, totalPages);
    const buttons = items.map(item => {
        if (item === '…') {
            return '<button type="button" class="pagination-ellipsis" aria-label="Go to page">…</button>';
        }
        const active = item === currentPage ? ' active' : '';
        return `<button class="pagination-btn${active}" data-page="${item}"${active ? ' aria-current="page"' : ''}>${item}</button>`;
    }).join('');

    paginationEl.innerHTML = `
        <button class="pagination-btn pagination-nav" data-page="${currentPage - 1}" ${currentPage === 1 ? 'disabled' : ''} aria-label="Previous page">‹</button>
        ${buttons}
        <button class="pagination-btn pagination-nav" data-page="${currentPage + 1}" ${currentPage === totalPages ? 'disabled' : ''} aria-label="Next page">›</button>
    `;
    paginationEl.classList.remove('hidden');

    paginationEl.querySelectorAll('.pagination-btn[data-page]').forEach(btn => {
        btn.addEventListener('click', () => {
            const page = parseInt(btn.dataset.page, 10);
            if (!Number.isNaN(page) && page >= 1 && page <= totalPages && page !== currentPage) {
                loadPosts(page);
            }
        });
    });

    paginationEl.querySelectorAll('.pagination-ellipsis').forEach(btn => {
        btn.addEventListener('click', openPageJump);
    });
}

async function loadPosts(page = 1) {
    if (isLoading) return;

    isLoading = true;
    const countRequest = ++countRequestId;
    currentPage = page;
    emptyState.classList.add('hidden');
    paginationEl.classList.add('hidden');
    // Drop observations for the outgoing page so they don't pin removed nodes.
    previewObserver.disconnect();
    clearMediaFormats();
    grid.innerHTML = '';
    loadingIndicator.classList.remove('hidden');

    try {
        const res = await fetch(`/api/posts?q=${encodeURIComponent(currentQuery)}&page=${page}&limit=${LIMIT}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        totalPosts = data.total;
        totalPages = Math.max(1, Math.ceil(data.total / LIMIT));
        if (countRequest === countRequestId) {
            statsEl.textContent = `${totalPosts.toLocaleString()} posts`;
        }

        grid.innerHTML = '';

        if (data.posts.length === 0) {
            emptyState.classList.remove('hidden');
        } else {
            const frag = document.createDocumentFragment();
            for (const post of data.posts) {
                frag.appendChild(createItem(post));
                if (post.id > maxId) maxId = post.id;
            }
            grid.appendChild(frag);
        }

        renderPagination();
        window.scrollTo(0, 0);
    } catch (e) {
        console.error('Failed to load posts', e);
        grid.innerHTML = '';
        showToast('Failed to load posts', 'error');
        statsEl.textContent = '';
        paginationEl.classList.add('hidden');
    } finally {
        isLoading = false;
        loadingIndicator.classList.add('hidden');
    }
}

/* ─── Modal ───────────────────────────────────────────────────────────────────── */
function openModal(post) {
    const request = ++modalMediaRequest;
    const imgContainer = modalImg.parentNode;
    imgContainer.querySelector('.modal-no-preview')?.remove();
    const oldVideo = imgContainer.querySelector('.modal-video');
    if (oldVideo) { oldVideo.pause(); oldVideo.removeAttribute('src'); oldVideo.remove(); }

    modalIdBadge.textContent = '#' + post.id;
    modalOpenLink.href = post.image_url;
    modalOpenLink.title = 'Open original file';
    modalOpenLink.style.display = '';

    const showNoPreview = () => {
        if (request !== modalMediaRequest) return;
        modalImg.style.display = 'none';
        if (!imgContainer.querySelector('.modal-no-preview')) {
            const ph = document.createElement('div');
            ph.className = 'modal-no-preview';
            ph.innerHTML = '<span class="no-preview-hint">Preview unavailable. Use the open file button to view the original.</span>';
            imgContainer.insertBefore(ph, modalImg);
        }
    };

    modalImg.onload = null;
    modalImg.onerror = showNoPreview;
    modalImg.style.display = 'block';
    modalImg.src = post.thumbnail_url;

    resolveMedia(post).then(media => {
        if (request !== modalMediaRequest) return;
        if (media.kind === 'video') {
            imgContainer.querySelector('.modal-no-preview')?.remove();
            modalImg.style.display = 'none';
            modalImg.onerror = null;
            const video = document.createElement('video');
            video.className = 'modal-video';
            video.controls = true;
            video.playsInline = true;
            video.preload = 'metadata';
            video.poster = post.thumbnail_url;
            video.src = media.url;
            video.onerror = () => {
                if (request !== modalMediaRequest) return;
                video.remove();
                showNoPreview();
            };
            imgContainer.insertBefore(video, modalImg);
            // The browser may require a second click after the format check.
            video.play().catch(() => {});
        } else {
            const full = new Image();
            full.onload = () => {
                if (request !== modalMediaRequest) return;
                imgContainer.querySelector('.modal-no-preview')?.remove();
                modalImg.onerror = showNoPreview;
                modalImg.style.display = 'block';
                modalImg.src = media.url;
            };
            full.onerror = () => {
                // Keep the thumbnail visible if the original cannot be decoded.
                if (request === modalMediaRequest && !modalImg.naturalWidth) showNoPreview();
            };
            full.src = media.url;
        }
    }).catch(showNoPreview);

    const tagHTML = (post.tags || '')
        .split(' ')
        .filter(Boolean)
        .map(t => `<span class="tag" data-type="general">${escapeHtml(t)}</span>`)
        .join('');

    const variantHTML = (post.variant || '')
        .split(',')
        .filter(Boolean)
        .map(t => `<span class="tag tag-variant">${escapeHtml(t.trim())}</span>`)
        .join('');

    const subvariantHTML = (post.subvariant || '')
        .split(',')
        .filter(Boolean)
        .map(t => `<span class="tag tag-subvariant">${escapeHtml(t.trim())}</span>`)
        .join('');

    const date = post.date_uploaded
        ? new Date(post.date_uploaded).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
        : 'Unknown';

    const size = (post.width && post.height) ? `${post.width} × ${post.height}` : '—';

    const classificationHTML = variantHTML || subvariantHTML
        ? `${variantHTML}${subvariantHTML}`
        : '';
    const classificationLabel = variantHTML && subvariantHTML
        ? 'Classification'
        : variantHTML ? 'Variant' : 'Subvariant';

    modalMeta.innerHTML = `
        <dl class="meta-facts">
            <div class="meta-fact">
                <dt>Uploader</dt>
                <dd>${post.uploader ? `<span class="tag uploader-search">${escapeHtml(post.uploader)}</span>` : 'Unknown'}</dd>
            </div>
            <div class="meta-fact meta-fact-inline">
                <dt>Size</dt>
                <dd>${escapeHtml(size)}</dd>
                <span class="meta-sep">·</span>
                <dt>Date</dt>
                <dd>${escapeHtml(date)}</dd>
            </div>
        </dl>
        ${classificationHTML ? `<div class="tags-section"><span class="tags-section-label">${classificationLabel}</span><div class="tags-row">${classificationHTML}</div></div>` : ''}
        ${tagHTML ? `<div class="tags-section"><span class="tags-section-label">Tags</span><div class="tags-row">${tagHTML}</div></div>` : ''}
    `;

    modalMeta.querySelectorAll('.tag').forEach(el => {
        el.addEventListener('click', (e) => {
            e.stopPropagation();
            const tag = el.classList.contains('uploader-search')
                ? 'uploader:"' + el.textContent.replaceAll('"', '') + '"' : el.textContent;
            searchInput.value = tag;
            updateClearButton();
            currentQuery = tag;
            closeModal();
            loadPosts(1);
        });
    });

    modal.classList.remove('hidden');
    document.body.style.overflow = 'hidden';
}

function closeModal() {
    ++modalMediaRequest;
    modal.classList.add('hidden');
    modalImg.src = '';
    modalImg.style.display = '';
    modalImg.onerror = null;
    modalImg.onload = null;
    modalOpenLink.style.display = '';
    const video = modalImg.parentNode.querySelector('.modal-video');
    if (video) { video.pause(); video.removeAttribute('src'); video.remove(); }
    document.body.style.overflow = '';
}

/* ─── Utilities ───────────────────────────────────────────────────────────────── */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = String(text);
    return div.innerHTML;
}

function updateClearButton() {
    if (searchInput.value.length > 0) {
        searchClear.classList.add('visible');
    } else {
        searchClear.classList.remove('visible');
    }
}

/* ─── Search ──────────────────────────────────────────────────────────────────── */
let debounceTimer;

searchInput.addEventListener('input', () => {
    updateClearButton();
    closeAutocomplete();
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
        updateAutocomplete();
    }, 80);
});

searchInput.addEventListener('keydown', (e) => {
    const items = autocomplete.querySelectorAll('.autocomplete-item');

    if (e.key === 'ArrowDown') {
        if (!autocomplete.classList.contains('active') || items.length === 0) return;
        e.preventDefault();
        selectedIndex = (selectedIndex + 1) % items.length;
        updateSelection(items);
    } else if (e.key === 'ArrowUp') {
        if (!autocomplete.classList.contains('active') || items.length === 0) return;
        e.preventDefault();
        selectedIndex = selectedIndex < 0 ? items.length - 1 : (selectedIndex - 1 + items.length) % items.length;
        updateSelection(items);
    } else if (e.key === 'Enter') {
        clearTimeout(debounceTimer);
        if (autocomplete.classList.contains('active') && selectedIndex >= 0 && items[selectedIndex]) {
            pickItem(items[selectedIndex]);
        } else {
            currentQuery = searchInput.value.trim();
            closeAutocomplete();
            loadPosts(1);
        }
    } else if (e.key === 'Escape') {
        closeAutocomplete();
    }
});

function updateSelection(items) {
    items.forEach((el, i) => {
        el.setAttribute('aria-selected', String(i === selectedIndex));
        if (i === selectedIndex) {
            el.classList.add('selected');
            searchInput.setAttribute('aria-activedescendant', el.id);
            const top = el.offsetTop;
            if (top < autocomplete.scrollTop) autocomplete.scrollTop = top;
            else if (top + el.offsetHeight > autocomplete.scrollTop + autocomplete.clientHeight) {
                autocomplete.scrollTop = top + el.offsetHeight - autocomplete.clientHeight;
            }
        } else {
            el.classList.remove('selected');
        }
    });
}

searchClear.addEventListener('click', () => {
    searchInput.value = '';
    updateClearButton();
    currentQuery = '';
    closeAutocomplete();
    loadPosts(1);
    searchInput.focus();
});

/* ─── Autocomplete ────────────────────────────────────────────────────────────── */
function closeAutocomplete() {
    ++autocompleteRequestId;
    if (autocompleteAbortController) autocompleteAbortController.abort();
    autocompleteAbortController = null;
    autocomplete.classList.remove('active');
    searchInput.setAttribute('aria-expanded', 'false');
    searchInput.removeAttribute('aria-activedescendant');
    selectedIndex = -1;
}

function searchToken() {
    const value = searchInput.value;
    const caret = searchInput.selectionStart ?? value.length;
    const tokens = [...value.matchAll(/(?:[^\s"]+|"[^"]*(?:"|$))+/g)];
    const found = tokens.find(t => t.index <= caret && caret <= t.index + t[0].length);
    const start = found ? found.index : caret;
    const word = found ? found[0] : '';
    const before = word.slice(0, caret - start);
    const match = word.match(/^(variant:|subvariant:|uploader:|tag:|id:)/i);
    const qualifier = match ? match[0].toLowerCase() : '';
    return {
        start,
        end: start + word.length,
        qualifier,
        prefix: word.slice(qualifier.length),
        lookup: before
    };
}

async function updateAutocomplete() {
    const token = searchToken();
    if (!token.prefix || !token.lookup.slice(token.qualifier.length)) return;

    const requestId = ++autocompleteRequestId;
    if (autocompleteAbortController) autocompleteAbortController.abort();
    autocompleteAbortController = new AbortController();

    try {
        // The tag index stores qualified variants under their full prefix.
        const lookup = token.qualifier + token.lookup.slice(token.qualifier.length);
        const res = await fetch('/api/tags?prefix=' + encodeURIComponent(lookup), {
            signal: autocompleteAbortController.signal
        });
        if (!res.ok) return;
        const data = await res.json();
        const latest = searchToken();
        if (requestId !== autocompleteRequestId || document.activeElement !== searchInput ||
            latest.start !== token.start || latest.end !== token.end ||
            latest.lookup !== token.lookup || latest.qualifier !== token.qualifier) return;

        const tags = (data.tags || []).filter(t =>
            token.qualifier ? t.startsWith(token.qualifier) :
                !t.startsWith('variant:') && !t.startsWith('subvariant:') && !t.startsWith('uploader:')
        );
        if (!tags.length) return;

        selectedIndex = -1;
        autocomplete.replaceChildren();
        tags.forEach((tag, index) => {
            const item = document.createElement('div');
            item.className = 'autocomplete-item';
            item.id = 'tag-option-' + index;
            item.setAttribute('role', 'option');
            item.setAttribute('aria-selected', 'false');
            item.textContent = tag;
            item.addEventListener('pointerdown', e => e.preventDefault());
            item.addEventListener('click', () => pickItem(item));
            autocomplete.appendChild(item);
        });
        autocomplete.scrollTop = 0;
        autocomplete.classList.add('active');
        searchInput.setAttribute('aria-expanded', 'true');
    } catch (e) {
        if (e.name !== 'AbortError') console.error('Autocomplete error:', e);
    }
}

function pickItem(el) {
    clearTimeout(debounceTimer);
    const token = searchToken();
    const value = searchInput.value;
    const suffix = value.slice(token.end);
    const separator = /^\s/.test(suffix) ? '' : ' ';
    const replacement = el.textContent;
    searchInput.value = value.slice(0, token.start) + replacement + separator + suffix;
    const caret = token.start + replacement.length + (separator ? 1 : 0);
    closeAutocomplete();
    searchInput.focus();
    searchInput.setSelectionRange(caret, caret);
    updateClearButton();
    currentQuery = searchInput.value.trim();
    loadPosts(1);
}

searchInput.addEventListener('blur', () => {
    clearTimeout(debounceTimer);
    closeAutocomplete();
});

document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-container')) {
        clearTimeout(debounceTimer);
        closeAutocomplete();
    }
});

/* ─── Modal events ────────────────────────────────────────────────────────────── */
document.querySelector('.modal-close').addEventListener('click', closeModal);
document.querySelector('.modal-backdrop').addEventListener('click', closeModal);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });

pageJumpForm.addEventListener('submit', (e) => {
    e.preventDefault();
    submitPageJump();
});
pageJumpEl.querySelector('.page-jump-cancel').addEventListener('click', closePageJump);
pageJumpEl.querySelector('.page-jump-backdrop').addEventListener('click', closePageJump);
document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (!backfillPrompt.classList.contains('hidden')) {
        hideBackfillPrompt();
        return;
    }
    if (!pageJumpEl.classList.contains('hidden')) closePageJump();
});

/* ─── Console helpers ────────────────────────────────────────────────────────── */
function addConsoleLine(message, type = 'info') {
    const line = document.createElement('div');
    line.className = `console-line ${type}`;
    const now = new Date();
    const time = now.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    line.innerHTML = `<span class="timestamp">${time}</span><span class="message">${escapeHtml(message)}</span>`;
    consoleOutput.appendChild(line);
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
}

function clearConsole() {
    consoleOutput.innerHTML = '';
}

/* ─── Scrape button ───────────────────────────────────────────────────────────── */
scrapeBtn.addEventListener('click', async () => {
    if (isScraping) {
        scrapeBtn.disabled = true;
        try {
            const res = await fetch('/api/scrape/stop', { method: 'POST' });
            const data = await res.json();
            addConsoleLine(data.message || 'Stop signal sent', 'system');
            showToast(data.message || 'Stop signal sent', 'info');
        } catch (e) {
            addConsoleLine('Failed to stop scrape: ' + e.message, 'error');
            showToast('Failed to stop scrape', 'error');
        } finally {
            scrapeBtn.disabled = false;
        }
        return;
    }

    await startScrape();
});

async function startScrape({ startId = null, endId = null, backfill = false, limit = null } = {}) {
    scrapeBtn.disabled = true;
    scrapeBtnIconPlay.classList.add('hidden');
    scrapeBtnIconStop.classList.remove('hidden');
    scrapeBtnLabel.textContent = 'Stop';

    const params = new URLSearchParams();
    if (startId != null) params.set('start_id', String(startId));
    if (endId != null) params.set('end_id', String(endId));
    if (backfill) params.set('backfill', 'true');
    if (limit != null) params.set('limit', String(limit));
    const qs = params.toString();
    const url = qs ? `/api/scrape/start?${qs}` : '/api/scrape/start';

    try {
        const res = await fetch(url, { method: 'POST' });
        console.log('Scrape start response status:', res.status);
        const data = await res.json();
        console.log('Scrape start response data:', data);
        if (data.error) {
            addConsoleLine(data.error, 'error');
            showToast(data.error, 'error');
            resetScrapeButton();
        } else {
            addConsoleLine(data.status?.message || 'Scrape started', 'system');
            setScrapeRunning(true);
        }
    } catch (e) {
        addConsoleLine('Failed to start scrape: ' + e.message, 'error');
        showToast('Failed to start scrape: ' + e.message, 'error');
        resetScrapeButton();
    } finally {
        scrapeBtn.disabled = false;
    }
}

function resetScrapeButton() {
    isScraping = false;
    scrapeBtn.classList.remove('running');
    scrapeBtnIconPlay.classList.remove('hidden');
    scrapeBtnIconStop.classList.add('hidden');
    scrapeBtnLabel.textContent = 'Scrape';
    consoleDot.classList.remove('active', 'error');
}

/* ─── Backfill prompt ────────────────────────────────────────────────────────── */
let pendingBackfill = null;

function showBackfillPrompt(backfill) {
    pendingBackfill = backfill;
    const missing = Number(backfill.missing || 0).toLocaleString();
    backfillMessage.textContent =
        `Caught up to the latest post. ${missing} posts are missing from the library. ` +
        `Scrape from the beginning for those?`;
    backfillPrompt.classList.remove('hidden');
    backfillYes.focus();
}

function hideBackfillPrompt() {
    backfillPrompt.classList.add('hidden');
    pendingBackfill = null;
}

async function acceptBackfill() {
    const offer = pendingBackfill;
    hideBackfillPrompt();
    if (!offer) return;
    addConsoleLine(
        `Starting backfill from post #1 (${Number(offer.missing).toLocaleString()} missing)…`,
        'system'
    );
    await startScrape({ startId: 1, endId: offer.end_id, backfill: true });
}

backfillYes.addEventListener('click', acceptBackfill);
backfillNo.addEventListener('click', hideBackfillPrompt);
backfillBackdrop.addEventListener('click', hideBackfillPrompt);

/* ─── Console toggle ─────────────────────────────────────────────────────────── */
consoleToggle.addEventListener('click', () => {
    const isOpen = !scrapeConsole.classList.contains('hidden');
    if (isOpen) {
        scrapeConsole.classList.add('hidden');
        consoleToggle.classList.remove('active');
    } else {
        scrapeConsole.classList.remove('hidden');
        consoleToggle.classList.add('active');
        consoleOutput.scrollTop = consoleOutput.scrollHeight;
    }
});

consoleClear.addEventListener('click', clearConsole);
consoleClose.addEventListener('click', () => {
    scrapeConsole.classList.add('hidden');
    consoleToggle.classList.remove('active');
});

/* ─── Scrape UI helpers ────────────────────────────────────────────────────────── */
function setScrapeRunning(running) {
    isScraping = running;
    if (running) {
        scrapeBtn.classList.add('running');
        scrapeBtnIconPlay.classList.add('hidden');
        scrapeBtnIconStop.classList.remove('hidden');
        scrapeBtnLabel.textContent = 'Stop';
        consoleDot.classList.add('active');
        consoleDot.classList.remove('error');
    } else {
        resetScrapeButton();
    }
}

/* ─── SSE ─────────────────────────────────────────────────────────────────────── */
// Refresh the displayed total from the catalog so retries and filtered searches
// cannot inflate it. Coalesce bursts of completed posts into one request.
function scheduleCountRefresh() {
    if (countRefreshTimer !== null) return;
    countRefreshTimer = setTimeout(async () => {
        countRefreshTimer = null;
        const request = ++countRequestId;
        const query = currentQuery;
        try {
            const res = await fetch('/api/count?q=' + encodeURIComponent(query));
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (request !== countRequestId || query !== currentQuery) return;
            totalPosts = data.total;
            totalPages = Math.max(1, Math.ceil(totalPosts / LIMIT));
            statsEl.textContent = `${totalPosts.toLocaleString()} posts`;
            renderPagination();
        } catch (e) {
            console.warn('Failed to refresh post count', e);
        }
    }, 300);
}

function connectSSE() {
    const es = new EventSource('/api/events');
    es.onopen = scheduleCountRefresh;

    es.onmessage = async (event) => {
        const data = JSON.parse(event.data);
        switch (data.type) {
            case 'post_start':
                addConsoleLine(`Scraping post #${data.data.id}...`, 'info');
                break;
            case 'console':
                addConsoleLine(data.data.message, data.data.level || 'info');
                break;
            case 'post_done':
                if (data.data.status === 'completed') {
                    scheduleCountRefresh();
                    addConsoleLine(`Post #${data.data.id} completed`, 'success');
                    handleNewPost(data.data.id);
                } else if (data.data.status === 'failed') {
                    addConsoleLine(`Post #${data.data.id} failed`, 'error');
                } else if (data.data.status === 'empty') {
                    addConsoleLine(`Post #${data.data.id} empty (404)`, 'warning');
                }
                break;
            case 'status':
                addConsoleLine(data.data.message, 'system');
                setScrapeRunning(true);
                break;
            case 'complete': {
                scheduleCountRefresh();
                setScrapeRunning(false);
                const s = data.data.stats;
                const msg = `Done — ${s.completed} saved, ${s.skipped} skipped, ${s.empty} empty, ${s.failed} failed`;
                addConsoleLine(msg, 'success');
                if (data.data.failure_limit_reached) {
                    const range = data.data.range || {};
                    const failureLimit = data.data.failure_limit || 30;
                    const shouldContinue = window.confirm(
                        `Scraping stopped after ${failureLimit} consecutive failed or empty posts. Check that Soybooru is responding, then continue scraping the remaining posts?`
                    );
                    if (shouldContinue) {
                        addConsoleLine('Continuing scrape after failure pause…', 'system');
                        await startScrape({
                            startId: range.start,
                            endId: range.end,
                            backfill: Boolean(range.backfill),
                            limit: range.limit,
                        });
                    } else {
                        showToast('Scrape paused after repeated failures', 'warning', 6000);
                    }
                } else {
                    showToast(msg, 'success', 6000);
                }
                if (data.data.backfill && data.data.backfill.missing > 0) {
                    showBackfillPrompt(data.data.backfill);
                }
                break;
            }
            case 'error':
                setScrapeRunning(false);
                addConsoleLine(`Error: ${data.data.message}`, 'error');
                showToast(`Scrape error: ${data.data.message}`, 'error', 6000);
                consoleDot.classList.add('error');
                break;
        }
    };

    es.onerror = () => {
        console.log('SSE lost, reconnecting in 3s…');
        es.close();
        setTimeout(connectSSE, 3000);
    };

    return es;
}

/* ─── New post (live update) ──────────────────────────────────────────────────── */
async function handleNewPost(postId) {
    try {
        const res = await fetch(`/api/recent?after_id=${postId - 1}`);
        const data = await res.json();
        const post = data.posts.find(p => p.id === postId);
        if (post) {
            if (currentQuery === '' && currentPage === 1 && window.scrollY < 200) {
                const item = createItem(post);
                item.style.animation = 'fadeIn 0.35s cubic-bezier(0.4,0,0.2,1)';
                grid.insertBefore(item, grid.firstChild);
            }
            if (post.id > maxId) maxId = post.id;
        }
    } catch (e) {
        console.error('Failed to fetch new post', e);
    }
}

/* ─── Scrape status poll ──────────────────────────────────────────────────────── */
/* Progress arrives over SSE; polling only covers a scrape started elsewhere
   (another tab, the CLI) or an SSE drop, so it idles when nothing is running. */
let statusPollTimer = null;

async function checkScrapeStatus() {
    try {
        const res = await fetch('/api/scrape/status');
        const data = await res.json();
        if (data.running || isScraping) scheduleCountRefresh();
        setScrapeRunning(Boolean(data.running));
    } catch {
        // silently ignore poll errors
    }
    scheduleStatusPoll();
}

function scheduleStatusPoll() {
    clearTimeout(statusPollTimer);
    if (document.hidden) return;
    statusPollTimer = setTimeout(checkScrapeStatus, isScraping ? 2000 : 15000);
}

document.addEventListener('visibilitychange', () => {
    if (document.hidden) clearTimeout(statusPollTimer);
    else checkScrapeStatus();
});

/* ─── Init ────────────────────────────────────────────────────────────────────── */
loadPosts(1);
connectSSE();
checkScrapeStatus();
