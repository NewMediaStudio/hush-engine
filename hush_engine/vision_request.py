"""One way to ask Apple's Vision about a picture, for text, faces, QR codes and barcodes."""

import hashlib
import os
import sys
import time

WAIT = 0.5      # seconds before the second try
_named = False


def _own_name():
    """Keep Apple's prepared text model apart from that of other Pythons.

    macOS stores the model it prepares for a program under the program's bundle ID, or under its name if it has none.
    Every Python is called "python", and those from python.org and Homebrew share the ID "org.python.python". If two
    different ones prepare it at the same time, each spoils the other's copy, and both then fail to read any text until
    they are restarted. So a Python takes a name of its own before it first uses Vision. Any other app keeps its own.
    """
    global _named
    if _named:
        return
    _named = True
    from Foundation import NSBundle, NSProcessInfo
    process, app = NSProcessInfo.processInfo(), NSBundle.mainBundle()
    bundle_id = app.bundleIdentifier()
    if bundle_id not in (None, "org.python.python", "com.apple.python3") or not process.processName().lower().startswith("python"):
        return
    name = "hush-engine-" + hashlib.sha256(os.path.realpath(sys.executable).encode()).hexdigest()[:8]
    process.setProcessName_(name)
    if bundle_id:
        app.infoDictionary()["CFBundleIdentifier"] = name


def perform(make_request, ci_image, problem):
    """The finished request. If Vision refuses, it is asked a second time.

    After a second refusal this raises RuntimeError(problem): a picture that was not checked must never pass as clean.
    """
    import Vision
    _own_name()
    for attempt in (1, 2):
        request = make_request()
        handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(ci_image, None)
        success, error = handler.performRequests_error_([request], None)
        if success:
            return request
        reason = f"{error.domain()} {error.code()}: {error.localizedDescription()}" if error else "no reason given"
        sys.stderr.write(f"[Vision] {problem}, try {attempt} of 2: {reason}\n")
        if attempt == 1:
            time.sleep(WAIT)
    raise RuntimeError(problem)
