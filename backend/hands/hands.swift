// JARVIS's hands: reads what an app shows and moves the pointer, clicks, types
// and scrolls. One command per run, JSON in and JSON out:
//
//     jarvis-hands <command> '<json>'
//
// Policy (which apps and which buttons are allowed) lives in tools/hands.py.
// This file enforces what must hold at the moment of acting: the click lands in
// the intended app, nothing is typed into a password field, and moving the
// mouse yourself stops it.
import AppKit
import ApplicationServices
import Vision

func emit(_ object: [String: Any]) {
    let data = (try? JSONSerialization.data(withJSONObject: object)) ?? Data("{\"success\":false}".utf8)
    FileHandle.standardOutput.write(data)
}

func fail(_ message: String, _ code: String = "failed") -> Never {
    emit(["success": false, "error": message, "code": code])
    exit(0)
}

let arguments = CommandLine.arguments
let command = arguments.count > 1 ? arguments[1] : ""
let input: [String: Any] = arguments.count > 2
    ? ((try? JSONSerialization.jsonObject(with: Data(arguments[2].utf8))) as? [String: Any] ?? [:]) : [:]

func number(_ key: String) -> Double? { (input[key] as? NSNumber)?.doubleValue }

// MARK: - Accessibility helpers

func attribute(_ element: AXUIElement, _ name: String) -> AnyObject? {
    var value: AnyObject?
    return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
}

func text(_ element: AXUIElement, _ name: String) -> String {
    guard let value = attribute(element, name) as? String else { return "" }
    return String(value.split(whereSeparator: { $0.isNewline }).joined(separator: " ").prefix(80))
        .trimmingCharacters(in: .whitespaces)
}

func children(_ element: AXUIElement) -> [AXUIElement] {
    attribute(element, kAXChildrenAttribute) as? [AXUIElement] ?? []
}

func frame(_ element: AXUIElement) -> CGRect? {
    guard let position = attribute(element, kAXPositionAttribute),
          let size = attribute(element, kAXSizeAttribute) else { return nil }
    var point = CGPoint.zero
    var extent = CGSize.zero
    guard AXValueGetValue(position as! AXValue, .cgPoint, &point),
          AXValueGetValue(size as! AXValue, .cgSize, &extent) else { return nil }
    return CGRect(origin: point, size: extent)
}

func isSecure(_ element: AXUIElement) -> Bool {
    text(element, kAXSubroleAttribute) == "AXSecureTextField" || text(element, kAXRoleAttribute) == "AXSecureTextField"
}

func requireTrust() {
    if !AXIsProcessTrusted() { fail("Accessibility permission is needed.", "needs_permission") }
}

let clickable: Set<String> = [
    "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
    "AXMenuButton", "AXMenuItem", "AXMenuBarItem", "AXComboBox", "AXDisclosureTriangle", "AXCell", "AXRow",
    "AXSlider", "AXSwitch",
]

/// The words that name an element. Text typed into fields is never returned.
func label(_ element: AXUIElement, role: String) -> String {
    let isField = role == "AXTextField" || role == "AXTextArea" || role == "AXComboBox"
    var names = [kAXTitleAttribute, kAXDescriptionAttribute]
    if isField { names.append("AXPlaceholderValue") }
    if role == "AXStaticText" { names.append(kAXValueAttribute) }
    names.append(kAXHelpAttribute)
    for name in names {
        let found = text(element, name)
        if !found.isEmpty { return found }
    }
    if let titled = attribute(element, kAXTitleUIElementAttribute) {
        let found = text(titled as! AXUIElement, kAXValueAttribute)
        if !found.isEmpty { return found }
    }
    if isField { return "" }
    // Rows, cells and web buttons are usually named by the text inside them.
    var queue = children(element).map { ($0, 1) }
    var looked = 0
    while !queue.isEmpty && looked < 20 {
        let (child, depth) = queue.removeFirst()
        looked += 1
        for name in [kAXValueAttribute, kAXTitleAttribute, kAXDescriptionAttribute] {
            let found = text(child, name)
            if !found.isEmpty { return found }
        }
        if depth < 3 { queue += children(child).map { ($0, depth + 1) } }
    }
    return ""
}

func elements(pid: pid_t) -> [[String: Any]] {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 1.0)
    // Electron apps such as Notion only describe themselves when asked to.
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)

    func scan() -> [[String: Any]] {
        var found: [[String: Any]] = []
        guard let window = (attribute(app, kAXFocusedWindowAttribute) as! AXUIElement?)
                ?? (attribute(app, kAXWindowsAttribute) as? [AXUIElement])?.first else { return found }
        let bounds = frame(window) ?? .infinite
        var queue: [AXUIElement] = [window]
        if let bar = attribute(app, kAXMenuBarAttribute) { queue += children(bar as! AXUIElement) }
        let deadline = Date().addingTimeInterval(4)
        var visited = 0
        var index = 0
        while index < queue.count && visited < 4000 && found.count < 350 && Date() < deadline {
            let element = queue[index]
            index += 1
            visited += 1
            let role = text(element, kAXRoleAttribute)
            let inMenuBar = role == "AXMenuBarItem"
            // A drop-down hangs outside the window, and exists to be read only while open.
            let inMenu = inMenuBar || role == "AXMenuItem"
            if clickable.contains(role) || role == "AXStaticText" || role == "AXImage" || role == "AXGroup" {
                var actionable = clickable.contains(role) || role == "AXStaticText"
                if !actionable {
                    var actions: CFArray?
                    if AXUIElementCopyActionNames(element, &actions) == .success,
                       let list = actions as? [String], list.contains(kAXPressAction) { actionable = true }
                }
                if actionable, let box = frame(element), box.width > 3, box.height > 3,
                   inMenu || bounds.contains(CGPoint(x: box.midX, y: box.midY)) {
                    let name = label(element, role: role)
                    let field = role == "AXTextField" || role == "AXTextArea" || role == "AXComboBox"
                    if !name.isEmpty || field {
                        found.append([
                            "role": role, "label": name, "x": Double(box.midX), "y": Double(box.midY),
                            "secure": isSecure(element),
                            "search": text(element, kAXSubroleAttribute) == "AXSearchField",
                            "enabled": (attribute(element, kAXEnabledAttribute) as? Bool) ?? true,
                        ])
                    }
                }
            }
            if !inMenuBar || attribute(element, kAXSelectedAttribute) as? Bool == true {
                queue += children(element)
            }
        }
        return found
    }

    var result = scan()
    if result.count < 8 {  // an app that has just been asked may need a moment
        Thread.sleep(forTimeInterval: 0.7)
        result = scan()
    }
    return result
}

func focused(pid: pid_t) -> [String: Any] {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    guard let value = attribute(app, kAXFocusedUIElementAttribute) else {
        return ["role": "", "secure": false, "search": false]
    }
    let element = value as! AXUIElement
    return ["role": text(element, kAXRoleAttribute), "secure": isSecure(element),
            "search": text(element, kAXSubroleAttribute) == "AXSearchField"]
}

func windows() -> [[String: Any]] {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] ?? []
    return list.compactMap { info in
        guard (info[kCGWindowLayer as String] as? Int) == 0,
              let owner = info[kCGWindowOwnerName as String] as? String,
              let pid = info[kCGWindowOwnerPID as String] as? Int,
              let id = info[kCGWindowNumber as String] as? Int,
              let box = info[kCGWindowBounds as String] as? [String: Double],
              (box["Width"] ?? 0) > 120, (box["Height"] ?? 0) > 80,
              (info[kCGWindowAlpha as String] as? Double ?? 1) > 0.05 else { return nil }
        return ["app": owner, "pid": pid, "id": id, "x": box["X"] ?? 0, "y": box["Y"] ?? 0,
                "width": box["Width"] ?? 0, "height": box["Height"] ?? 0]
    }
}

// MARK: - The visible pointer

final class Halo: NSView {
    var ripple: CGFloat = 0
    override func draw(_ dirtyRect: NSRect) {
        let centre = CGPoint(x: bounds.midX, y: bounds.midY)
        let cyan = NSColor(calibratedRed: 0.35, green: 0.9, blue: 1.0, alpha: 1)
        let shadow = NSShadow()
        shadow.shadowColor = cyan
        shadow.shadowBlurRadius = 12
        shadow.set()
        func ring(_ radius: CGFloat, _ alpha: CGFloat, _ width: CGFloat) {
            cyan.withAlphaComponent(alpha).setStroke()
            let path = NSBezierPath(ovalIn: NSRect(x: centre.x - radius, y: centre.y - radius,
                                                   width: radius * 2, height: radius * 2))
            path.lineWidth = width
            path.stroke()
        }
        ring(20, 0.95, 2.5)
        if ripple > 0 { ring(20 + 34 * ripple, 1 - ripple, 3) }
        let tag = NSRect(x: centre.x + 16, y: centre.y - 36, width: 58, height: 18)
        cyan.withAlphaComponent(0.95).setFill()
        NSBezierPath(roundedRect: tag, xRadius: 9, yRadius: 9).fill()
        ("JARVIS" as NSString).draw(at: CGPoint(x: tag.minX + 8, y: tag.minY + 3), withAttributes: [
            .font: NSFont.systemFont(ofSize: 10, weight: .bold), .foregroundColor: NSColor.black])
    }
}

final class Pointer {
    private let size: CGFloat = 160
    private let window: NSWindow
    private let halo: Halo

    init() {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        halo = Halo(frame: NSRect(x: 0, y: 0, width: size, height: size))
        window = NSWindow(contentRect: halo.frame, styleMask: .borderless, backing: .buffered, defer: false)
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.level = .screenSaver
        window.ignoresMouseEvents = true
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        window.contentView = halo
    }

    func show(at point: CGPoint) {
        let height = NSScreen.screens.first?.frame.height ?? 0
        window.setFrameOrigin(CGPoint(x: point.x - size / 2, y: height - point.y - size / 2))
        window.orderFrontRegardless()
        halo.needsDisplay = true
    }

    func pause(_ seconds: Double) {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds))
    }

    func ripple(at point: CGPoint) {
        for step in 1...14 {
            halo.ripple = CGFloat(step) / 14
            show(at: point)
            pause(0.022)
        }
    }

    /// Glide there. Returns false if the user took the mouse.
    func glide(to target: CGPoint) -> Bool {
        let start = CGEvent(source: nil)?.location ?? target
        let distance = hypot(target.x - start.x, target.y - start.y)
        let duration = min(0.75, 0.28 + Double(distance) / 2600)
        let steps = Int(duration * 90)
        var expected = start
        for step in 1...max(1, steps) {
            let now = CGEvent(source: nil)?.location ?? expected
            if step > 3 && hypot(now.x - expected.x, now.y - expected.y) > 40 { return false }
            let t = Double(step) / Double(max(1, steps))
            let eased = CGFloat(t < 0.5 ? 4 * t * t * t : 1 - pow(-2 * t + 2, 3) / 2)
            let point = CGPoint(x: start.x + (target.x - start.x) * eased, y: start.y + (target.y - start.y) * eased)
            CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: point,
                    mouseButton: .left)?.post(tap: .cghidEventTap)
            expected = point
            show(at: point)
            pause(duration / Double(max(1, steps)))
        }
        pause(0.12)
        let settled = CGEvent(source: nil)?.location ?? target
        return hypot(settled.x - target.x, settled.y - target.y) <= 40
    }
}

func owner(at point: CGPoint) -> pid_t? {
    var element: AXUIElement?
    let system = AXUIElementCreateSystemWide()
    guard AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &element) == .success,
          let found = element else { return nil }
    var pid: pid_t = 0
    return AXUIElementGetPid(found, &pid) == .success ? pid : nil
}

/// A window brought forward may still be sliding into place, so look more than once.
func belongs(_ point: CGPoint, to pid: pid_t) -> Bool {
    for attempt in 0..<5 {
        if owner(at: point) == pid { return true }
        if attempt < 4 { Thread.sleep(forTimeInterval: 0.3) }
    }
    return false
}

func requireFront(_ pid: pid_t) {
    if NSWorkspace.shared.frontmostApplication?.processIdentifier != pid {
        fail("That app is no longer in front, so I stopped.", "not_front")
    }
}

// MARK: - Keys

let keyCodes: [String: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13,
    "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25,
    "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
    "l": 37, "j": 38, "k": 40, "n": 45, "m": 46, "tab": 48, "space": 49, "delete": 51, "escape": 53,
    ",": 43, ".": 47, "/": 44, "left": 123, "right": 124, "down": 125, "up": 126, "pageup": 116,
    "pagedown": 121, "home": 115, "end": 119,
]

// MARK: - Commands

switch command {
case "status":
    if input["prompt"] as? Bool == true {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
    }
    emit(["success": true, "trusted": AXIsProcessTrusted()])

case "windows":
    let front = NSWorkspace.shared.frontmostApplication
    emit(["success": true, "windows": windows(), "front": front?.localizedName ?? "",
          "front_pid": Int(front?.processIdentifier ?? 0)])

case "elements":
    requireTrust()
    guard let pid = number("pid") else { fail("No app was given.") }
    emit(["success": true, "elements": elements(pid: pid_t(pid))])

case "focused":
    requireTrust()
    guard let pid = number("pid") else { fail("No app was given.") }
    emit(["success": true, "focused": focused(pid: pid_t(pid))])

case "click", "move":
    requireTrust()
    guard let x = number("x"), let y = number("y"), let pid = number("pid") else { fail("No target was given.") }
    let target = CGPoint(x: x, y: y)
    if !belongs(target, to: pid_t(pid)) { fail("Something else is covering that spot, so I did not click.", "covered") }
    let pointer = Pointer()
    if !pointer.glide(to: target) { fail("You moved the mouse, so I stopped.", "taken_over") }
    if command == "click" {
        if owner(at: target) != pid_t(pid) { fail("The screen changed, so I did not click.", "covered") }
        let right = input["right"] as? Bool == true
        let count = Int(number("count") ?? 1)
        for click in 1...max(1, min(2, count)) {
            for type in right ? [CGEventType.rightMouseDown, .rightMouseUp] : [.leftMouseDown, .leftMouseUp] {
                let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: target,
                                    mouseButton: right ? .right : .left)
                event?.setIntegerValueField(.mouseEventClickState, value: Int64(click))
                event?.post(tap: .cghidEventTap)
                Thread.sleep(forTimeInterval: 0.035)
            }
        }
    }
    pointer.ripple(at: target)
    emit(["success": true])

case "type":
    requireTrust()
    guard let words = input["text"] as? String, let pid = number("pid") else { fail("Nothing to type.") }
    requireFront(pid_t(pid))
    for character in words {
        if focused(pid: pid_t(pid))["secure"] as? Bool == true { fail("I never type into password fields.", "secure") }
        requireFront(pid_t(pid))
        let units = Array(String(character).utf16)
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)
            event?.flags = []
            event?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
            event?.post(tap: .cghidEventTap)
        }
        Thread.sleep(forTimeInterval: 0.012)
    }
    emit(["success": true])

case "key":
    requireTrust()
    guard let combo = input["keys"] as? String, let pid = number("pid") else { fail("No key was given.") }
    var flags: CGEventFlags = []
    var key: CGKeyCode?
    for part in combo.lowercased().split(separator: "+").map(String.init) {
        switch part {
        case "cmd": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "alt": flags.insert(.maskAlternate)
        case "ctrl": flags.insert(.maskControl)
        default: key = keyCodes[part]
        }
    }
    guard let code = key else { fail("I do not know that key.") }
    requireFront(pid_t(pid))
    for down in [true, false] {
        let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down)
        event?.flags = flags
        event?.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 0.03)
    }
    emit(["success": true])

case "scroll":
    requireTrust()
    guard let x = number("x"), let y = number("y"), let pid = number("pid"), let lines = number("lines") else {
        fail("No scroll was given.")
    }
    let target = CGPoint(x: x, y: y)
    if owner(at: target) != pid_t(pid) { fail("Something else is covering that window.", "covered") }
    let pointer = Pointer()
    if !pointer.glide(to: target) { fail("You moved the mouse, so I stopped.", "taken_over") }
    for _ in 0..<8 {
        CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: Int32(lines / 8), wheel2: 0,
                wheel3: 0)?.post(tap: .cghidEventTap)
        pointer.pause(0.025)
    }
    emit(["success": true])

case "ocr":
    guard let path = input["path"] as? String else { fail("No picture was given.") }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    do { try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([request]) }
    catch { fail("I could not read the picture.") }
    let lines: [[String: Any]] = (request.results ?? []).compactMap { observation in
        guard let best = observation.topCandidates(1).first else { return nil }
        let box = observation.boundingBox
        // Vision measures from the bottom; the screen measures from the top.
        return ["label": String(best.string.prefix(80)), "cx": Double(box.midX), "cy": Double(1 - box.midY)]
    }
    emit(["success": true, "lines": lines])

default:
    fail("Unknown command.")
}
