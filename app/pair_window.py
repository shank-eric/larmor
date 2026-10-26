"""The Pair phone window: a native panel with the QR code, the URL under it and a Copy button.

AppKit only (PyObjC, already in Larmor's venv for the menu bar). The window holds the pairing
URL, which has the token in it, so it keeps nothing after it closes: closing drops the
references, and Copy puts the URL on the clipboard only when pressed.
"""
import objc
from AppKit import (NSApp, NSBackingStoreBuffered, NSBezelStyleRounded, NSButton, NSData,
                    NSFont, NSImage, NSImageScaleProportionallyUpOrDown, NSImageView,
                    NSMakeRect, NSPasteboard, NSPasteboardTypeString, NSTextField,
                    NSWindow, NSWindowStyleMaskClosable, NSWindowStyleMaskTitled)
from Foundation import NSObject

WIDTH, QR_SIDE, PAD = 380, 300, 20
HEIGHT = 540


class _Target(NSObject):
    """Receives the buttons' clicks; set as each button's target."""

    def initWithWindow_url_(self, window, url):
        self = objc.super(_Target, self).init()
        if self is None:
            return None
        self.window, self.url = window, url
        return self

    def copyUrl_(self, sender):
        board = NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(self.url, NSPasteboardTypeString)
        sender.setTitle_("Copied")

    def done_(self, _sender):
        self.window.close()


def _label(text, frame, size=12, bold=False, selectable=False, mono=False):
    field = NSTextField.alloc().initWithFrame_(frame)
    field.setStringValue_(text)
    field.setEditable_(False)
    field.setBordered_(False)
    field.setDrawsBackground_(False)
    field.setSelectable_(selectable)
    field.cell().setWraps_(True)
    field.setFont_(NSFont.monospacedSystemFontOfSize_weight_(size, 0.0) if mono
                   else NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    return field


class PairWindow:
    """show() opens it (and brings the menu-bar app forward so it's visible). One at a time:
    showing again replaces the picture and URL with the new ones."""

    def __init__(self):
        self.window = None
        self.target = None

    def show(self, url: str, png: bytes, notes) -> None:
        self.close()
        window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, WIDTH, HEIGHT), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered, False)
        window.setTitle_("Pair phone")
        window.setReleasedWhenClosed_(False)
        content = window.contentView()
        target = _Target.alloc().initWithWindow_url_(window, url)
        y = HEIGHT - PAD
        y -= 40
        content.addSubview_(_label(notes[0], NSMakeRect(PAD, y, WIDTH - 2 * PAD, 36), 12))
        y -= QR_SIDE + 10
        image = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png, len(png)))
        view = NSImageView.alloc().initWithFrame_(NSMakeRect((WIDTH - QR_SIDE) / 2, y, QR_SIDE, QR_SIDE))
        view.setImage_(image)
        view.setImageScaling_(NSImageScaleProportionallyUpOrDown)
        content.addSubview_(view)
        y -= 70
        content.addSubview_(_label(url, NSMakeRect(PAD, y, WIDTH - 2 * PAD, 60), 11,
                                   selectable=True, mono=True))
        y -= 34
        copy = NSButton.alloc().initWithFrame_(NSMakeRect(PAD, y, 110, 28))
        copy.setTitle_("Copy URL")
        copy.setBezelStyle_(NSBezelStyleRounded)
        copy.setTarget_(target)
        copy.setAction_("copyUrl:")
        content.addSubview_(copy)
        done = NSButton.alloc().initWithFrame_(NSMakeRect(WIDTH - PAD - 90, y, 90, 28))
        done.setTitle_("Done")
        done.setBezelStyle_(NSBezelStyleRounded)
        done.setKeyEquivalent_("\r")
        done.setTarget_(target)
        done.setAction_("done:")
        content.addSubview_(done)
        y -= 50
        content.addSubview_(_label(notes[1], NSMakeRect(PAD, y, WIDTH - 2 * PAD, 40), 11, bold=True))
        window.center()
        self.window, self.target = window, target
        NSApp.activateIgnoringOtherApps_(True)
        window.makeKeyAndOrderFront_(None)

    def close(self) -> None:
        if self.window is not None:
            self.window.close()
        self.window = self.target = None          # the URL (with the token) goes with them

    def snapshot_png(self) -> bytes:
        """The window's contents as PNG, for checking the layout without showing it."""
        from AppKit import NSBitmapImageRep, NSPNGFileType
        view = self.window.contentView()
        rep = view.bitmapImageRepForCachingDisplayInRect_(view.bounds())
        view.cacheDisplayInRect_toBitmapImageRep_(view.bounds(), rep)
        return bytes(rep.representationUsingType_properties_(NSPNGFileType, {}))
