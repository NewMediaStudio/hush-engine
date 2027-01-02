"""One way to ask Apple's Vision about a picture, for text, faces, QR codes and barcodes."""

import hashlib
import os
import sys
import threading
import time

WAIT = 0.5      # seconds before the second try
LIMIT = 180     # seconds for one try. A page takes up to 5, the first one in a new home folder about 60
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


# Longest side, in pixels, that Vision gets to see. From about 12,000 it misses nearly everything on an upright page, or
# gives a wrong place, and reports no error
LONGEST_SIDE = 8000


def _smaller(ci_image):
    """A picture Vision can handle. It gives places as fractions of the picture, so they stay the same."""
    from Quartz import CGAffineTransformMakeScale
    size = ci_image.extent().size
    scale = LONGEST_SIDE / max(size.width, size.height)
    return ci_image if scale >= 1 else ci_image.imageByApplyingTransform_highQualityDownsample_(CGAffineTransformMakeScale(scale, scale), True)


def _ask(request, ci_image):
    """Whether Vision finished the request, and why not.

    Vision can fail to answer at all, and a call to it cannot be stopped. So it runs in a thread of its own, which is left
    behind when the time is up.
    """
    import objc
    import Vision
    answer = []

    def run():
        try:
            with objc.autorelease_pool():
                handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(ci_image, None)
                success, error = handler.performRequests_error_([request], None)
                answer.append((success, f"{error.domain()} {error.code()}: {error.localizedDescription()}" if error else "no reason given"))
        except Exception as e:
            answer.append((False, f"{type(e).__name__}: {e}"))
    thread = threading.Thread(target=run, name="vision", daemon=True)
    thread.start()
    thread.join(LIMIT)
    return answer[0] if answer else (False, f"no answer in {LIMIT} seconds")


def perform(make_request, ci_image, problem):
    """The finished request. If Vision refuses or does not answer, it is asked a second time.

    After a second failure this raises RuntimeError(problem): a picture that was not checked must never pass as clean.
    """
    _own_name()
    ci_image = _smaller(ci_image)
    for attempt in (1, 2):
        request = make_request()
        success, reason = _ask(request, ci_image)
        if success:
            return request
        sys.stderr.write(f"[Vision] {problem}, try {attempt} of 2: {reason}\n")
        if attempt == 1:
            time.sleep(WAIT)
    raise RuntimeError(problem)
