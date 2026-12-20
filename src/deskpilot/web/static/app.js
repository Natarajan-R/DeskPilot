/* DeskPilot minimal local script — keeps CSP free of 'unsafe-inline'. */
(function () {
  "use strict";

  document.addEventListener("submit", function (event) {
    var form = event.target;
    if (!form || typeof form.getAttribute !== "function") {
      return;
    }
    var message = form.getAttribute("data-confirm");
    if (message && !window.confirm(message)) {
      event.preventDefault();
      return;
    }
    var busy = form.getAttribute("data-busy");
    if (busy) {
      var buttons = form.querySelectorAll("button[type=submit]");
      window.setTimeout(function () {
        for (var i = 0; i < buttons.length; i++) {
          buttons[i].disabled = true;
          buttons[i].classList.add("is-busy");
          buttons[i].textContent = busy;
        }
      }, 0);
    }
  });

  document.addEventListener("change", function (event) {
    var el = event.target;
    if (!el || typeof el.hasAttribute !== "function") {
      return;
    }
    if (el.hasAttribute("data-autosubmit") && el.form) {
      el.form.submit();
    }
  });

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!target || typeof target.closest !== "function") {
      return;
    }
    var button = target.closest("[data-copy-target]");
    if (!button) {
      return;
    }
    var id = button.getAttribute("data-copy-target");
    var source = id ? document.getElementById(id) : null;
    if (!source) {
      return;
    }
    var label = button.textContent || "Copy";
    var done = function () {
      button.textContent = "Copied";
      window.setTimeout(function () {
        button.textContent = label;
      }, 1500);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(source.innerText).then(done);
    } else {
      var range = document.createRange();
      range.selectNodeContents(source);
      var selection = window.getSelection();
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
      document.execCommand("copy");
      done();
    }
  });
})();

