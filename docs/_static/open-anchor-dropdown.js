// Open the collapsed dropdown (<details>) that a link points into, e.g.
// installation.html#installation-check-cuda, and scroll to it. Not every
// browser opens a closed <details> on its own when following a link.
(function () {
  function openTarget() {
    const id = decodeURIComponent(window.location.hash.slice(1));
    if (!id) {
      return;
    }
    const target = document.getElementById(id);
    if (!target) {
      return;
    }
    let opened = false;
    for (let el = target; el; el = el.parentElement) {
      if (el.tagName === "DETAILS" && !el.open) {
        el.open = true;
        opened = true;
      }
    }
    if (opened) {
      target.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", openTarget);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", openTarget);
  } else {
    openTarget();
  }
})();
