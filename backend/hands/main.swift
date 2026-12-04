// JARVIS's hands: reads what an app shows and clicks, types and scrolls in it.
// One command per run, JSON in and JSON out:
//
//     jarvis-hands <command> '<json>'
//
// `jarvis-hands overlay` is different: it stays running and draws what JARVIS is
// doing (see overlay.swift).
//
// Policy (which apps and which buttons are allowed) lives in tools/hands.py.
// This file enforces what must hold at the moment of acting: the click lands in
// the intended app, nothing is typed into a password field, and moving the
// mouse yourself stops it. The user's pointer is only borrowed for the instant
// of a click or scroll, then put back.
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

/// Set by creating the file named in "cancel": the user has said stop.
func cancelled() -> Bool {
    guard let marker = input["cancel"] as? String else { return false }
    return FileManager.default.fileExists(atPath: marker)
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

/// A link wrapping several lines has a frame whose middle may be empty space, so aim
/// at the largest piece of text inside it instead.
func solidPart(_ link: AXUIElement, within bounds: CGRect) -> CGRect? {
    var queue = children(link).map { ($0, 1) }
    var index = 0
    var best: CGRect?
    while index < queue.count && index < 30 {
        let (child, depth) = queue[index]
        index += 1
        let role = text(child, kAXRoleAttribute)
        if role == "AXStaticText", let box = frame(child), box.width > 3, box.height > 3,
           bounds.contains(CGPoint(x: box.midX, y: box.midY)),
           box.width * box.height > (best.map { $0.width * $0.height } ?? 0) {
            best = box
        }
        if depth < 5 { queue += children(child).map { ($0, depth + 1) } }
    }
    return best
}

func elements(pid: pid_t, browser: Bool) -> [[String: Any]] {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 1.0)
    // Electron apps such as Notion only describe themselves when asked to.
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    // Browsers describe the page itself only to an assistive client.
    if browser { AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue) }

    func scan() -> [[String: Any]] {
        var found: [[String: Any]] = []
        guard let window = (attribute(app, kAXFocusedWindowAttribute) as! AXUIElement?)
                ?? (attribute(app, kAXWindowsAttribute) as? [AXUIElement])?.first else { return found }
        let bounds = frame(window) ?? .infinite
        var queue: [(AXUIElement, Bool)] = [(window, false)]   // the flag marks what is inside a web page
        if let bar = attribute(app, kAXMenuBarAttribute) { queue += children(bar as! AXUIElement).map { ($0, false) } }
        let deadline = Date().addingTimeInterval(4)
        var visited = 0
        var index = 0
        while index < queue.count && visited < (browser ? 8000 : 4000) && found.count < 350 && Date() < deadline {
            let (element, inPage) = queue[index]
            index += 1
            visited += 1
            let role = text(element, kAXRoleAttribute)
            let page = inPage || role == "AXWebArea"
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
                if actionable, var box = frame(element), box.width > 3, box.height > 3,
                   inMenu || bounds.contains(CGPoint(x: box.midX, y: box.midY)) {
                    if page && role == "AXLink", let part = solidPart(element, within: bounds) { box = part }
                    let name = label(element, role: role)
                    let field = role == "AXTextField" || role == "AXTextArea" || role == "AXComboBox"
                    if !name.isEmpty || field {
                        var item: [String: Any] = [
                            "role": role, "label": name, "x": Double(box.midX), "y": Double(box.midY),
                            "w": Double(box.width), "h": Double(box.height),
                            "secure": isSecure(element),
                            "search": text(element, kAXSubroleAttribute) == "AXSearchField",
                            "enabled": (attribute(element, kAXEnabledAttribute) as? Bool) ?? true,
                            "web": page,
                        ]
                        if role == "AXLink", let address = attribute(element, "AXURL") as? URL {
                            item["url"] = String(address.absoluteString.prefix(300))
                        }
                        found.append(item)
                    }
                }
            }
            if !inMenuBar || attribute(element, kAXSelectedAttribute) as? Bool == true {
                queue += children(element).map { ($0, page) }
            }
        }
        return found
    }

    var result = scan()
    // An app that has just been asked may need a moment, a browser especially for the page itself.
    if result.count < 8 || (browser && !result.contains { $0["web"] as? Bool == true }) {
        Thread.sleep(forTimeInterval: 0.8)
        result = scan()
    }
    return result
}

func focused(pid: pid_t) -> [String: Any] {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    guard let value = attribute(app, kAXFocusedUIElementAttribute) else {
        return ["role": "", "secure": false, "search": false, "label": ""]
    }
    let element = value as! AXUIElement
    let role = text(element, kAXRoleAttribute)
    // A box inside a web page is not the browser's own address bar, whatever it is called.
    var inPage = false
    var above: AXUIElement? = element
    for _ in 0..<60 {
        guard let current = above else { break }
        if text(current, kAXRoleAttribute) == "AXWebArea" { inPage = true; break }
        above = attribute(current, kAXParentAttribute) as! AXUIElement?
    }
    return ["role": role, "secure": isSecure(element), "label": label(element, role: role), "web": inPage,
            "search": text(element, kAXSubroleAttribute) == "AXSearchField"]
}

/// Whether this process is WhatsApp. Its name carries an invisible direction mark.
func isWhatsApp(_ pid: pid_t) -> Bool {
    guard let running = NSRunningApplication(processIdentifier: pid) else { return false }
    let name = (running.localizedName ?? "").replacingOccurrences(of: "\u{200E}", with: "").lowercased()
    return (running.bundleIdentifier ?? "").lowercased().contains("whatsapp") || name == "whatsapp"
}

/// For the approved-send check only: the focused box's text and the texts that may name the
/// open chat. Refuses any app but WhatsApp and any password field. Nothing here is logged.
func chat(pid: pid_t) -> [String: Any] {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 1.0)
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    var box: [String: Any] = ["role": "", "secure": false, "value": ""]
    if let value = attribute(app, kAXFocusedUIElementAttribute) {
        let element = value as! AXUIElement
        if isSecure(element) { fail("That is a password field.", "secure") }
        let role = text(element, kAXRoleAttribute)
        box["role"] = role
        box["search"] = text(element, kAXSubroleAttribute) == "AXSearchField"
        box["label"] = text(element, kAXDescriptionAttribute)
        if role == "AXTextArea" || role == "AXTextField" || role == "AXComboBox" {
            // Read whole, not through text(), which shortens and joins lines.
            box["value"] = String(((attribute(element, kAXValueAttribute) as? String) ?? "").prefix(2000))
            // Some boxes report their grey hint as their value while empty.
            box["placeholder"] = text(element, "AXPlaceholderValue")
        }
        if let place = frame(element) {
            box["x"] = Double(place.minX)
            box["y"] = Double(place.minY)
            box["w"] = Double(place.width)
            box["h"] = Double(place.height)
        }
    }
    var texts: [[String: Any]] = []
    var bounds: [String: Double] = [:]
    if let window = attribute(app, kAXFocusedWindowAttribute) as! AXUIElement? {
        if let place = frame(window) {
            bounds = ["x": Double(place.minX), "y": Double(place.minY), "width": Double(place.width),
                      "height": Double(place.height)]
        }
        let title = text(window, kAXTitleAttribute)
        if !title.isEmpty { texts.append(["text": title, "title": true]) }
        let top = frame(window).map { $0.minY + max(160, $0.height * 0.3) } ?? .infinity
        var queue = children(window)
        var index = 0
        let deadline = Date().addingTimeInterval(2)
        while index < queue.count && index < 3000 && texts.count < 150 && Date() < deadline {
            let element = queue[index]
            index += 1
            let role = text(element, kAXRoleAttribute)
            if role == "AXTextArea" || role == "AXTextField" || role == "AXComboBox" { continue }
            if let place = frame(element), place.minY <= top,
               role == "AXStaticText" || role == "AXHeading" || role == "AXButton" || role == "AXGroup" {
                for name in [kAXValueAttribute, kAXTitleAttribute, kAXDescriptionAttribute] {
                    let found = text(element, name)
                    if !found.isEmpty {
                        texts.append(["text": found, "x": Double(place.midX), "y": Double(place.midY)])
                        break
                    }
                }
            }
            queue += children(element)
        }
    }
    return ["focused": box, "window": bounds, "texts": texts]
}

// MARK: - Smooth scrolling

/// The part of the front window that scrolls: the largest web page in it, or else the window.
func scrollArea(pid: pid_t) -> (AXUIElement, CGRect)? {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 1.0)
    guard let window = (attribute(app, kAXFocusedWindowAttribute) as! AXUIElement?)
            ?? (attribute(app, kAXWindowsAttribute) as? [AXUIElement])?.first,
          let bounds = frame(window) else { return nil }
    var queue = [window]
    var index = 0
    var best: (AXUIElement, CGRect)?
    while index < queue.count && index < 1500 {
        let element = queue[index]
        index += 1
        if text(element, kAXRoleAttribute) == "AXWebArea", let box = frame(element) {
            let shown = box.intersection(bounds)
            if shown.width * shown.height > (best.map { $0.1.width * $0.1.height } ?? 40_000) { best = (element, shown) }
            continue
        }
        queue += children(element)
    }
    return best ?? (window, bounds)
}

/// Small things now on screen and how far down they are, to tell whether the page moved.
func landmarks(_ root: AXUIElement, within view: CGRect) -> [(AXUIElement, CGFloat)] {
    var found: [(AXUIElement, CGFloat)] = []
    var stack = children(root)
    var visited = 0
    let deadline = Date().addingTimeInterval(1.5)
    while let element = stack.popLast(), found.count < 120, visited < 2500, Date() < deadline {
        visited += 1
        let box = frame(element)
        // Anything wholly off screen is skipped, with all it contains.
        if let box = box, box.width > 0, box.height > 0, !box.intersects(view) { continue }
        let inside = children(element)
        if inside.isEmpty {
            if let box = box, box.height > 0, box.height < view.height * 0.8 { found.append((element, box.minY)) }
        } else {
            stack += inside
        }
    }
    return found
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

// MARK: - Borrowing the pointer

func pointerLocation() -> CGPoint? { CGEvent(source: nil)?.location }

/// Wait while the overlay's cursor travels. False if the user moves the mouse.
func waitStill(_ seconds: Double) -> Bool {
    let start = pointerLocation()
    let deadline = Date().addingTimeInterval(min(max(seconds, 0), 2))
    repeat {
        if let from = start, let now = pointerLocation(), hypot(now.x - from.x, now.y - from.y) > 40 {
            return false
        }
        Thread.sleep(forTimeInterval: 0.012)
    } while Date() < deadline
    return true
}

func movePointer(to point: CGPoint) {
    CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: point,
            mouseButton: .left)?.post(tap: .cghidEventTap)
}

/// Put the pointer back where the user had it, without generating a mouse event.
func restorePointer(_ point: CGPoint?) {
    guard let point = point else { return }
    CGWarpMouseCursorPosition(point)
    CGAssociateMouseAndMouseCursorPosition(1)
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
case "overlay":
    runOverlay()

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
    emit(["success": true, "elements": elements(pid: pid_t(pid), browser: input["browser"] as? Bool == true)])

case "focused":
    requireTrust()
    guard let pid = number("pid") else { fail("No app was given.") }
    emit(["success": true, "focused": focused(pid: pid_t(pid))])

case "chat":
    requireTrust()
    guard let pid = number("pid") else { fail("No app was given.") }
    if !isWhatsApp(pid_t(pid)) { fail("I only read the open chat in WhatsApp.", "refused") }
    var reply = chat(pid: pid_t(pid))
    reply["success"] = true
    emit(reply)

case "click":
    requireTrust()
    guard let x = number("x"), let y = number("y"), let pid = number("pid") else { fail("No target was given.") }
    let target = CGPoint(x: x, y: y)
    if !belongs(target, to: pid_t(pid)) { fail("Something else is covering that spot, so I did not click.", "covered") }
    if !waitStill(number("travel") ?? 0) { fail("You moved the mouse, so I stopped.", "taken_over") }
    if cancelled() { fail("Stopped.", "stopped") }
    let home = pointerLocation()
    movePointer(to: target)
    Thread.sleep(forTimeInterval: 0.04)
    if owner(at: target) != pid_t(pid) {
        restorePointer(home)
        fail("The screen changed, so I did not click.", "covered")
    }
    if cancelled() {
        restorePointer(home)
        fail("Stopped.", "stopped")
    }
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
    Thread.sleep(forTimeInterval: 0.09)   // let the app take the click before the pointer leaves
    restorePointer(home)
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
    if !waitStill(number("travel") ?? 0) { fail("You moved the mouse, so I stopped.", "taken_over") }
    if cancelled() { fail("Stopped.", "stopped") }
    let home = pointerLocation()
    movePointer(to: target)
    Thread.sleep(forTimeInterval: 0.06)   // the move arrives a moment after it is sent
    for _ in 0..<8 {
        let event = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: Int32(lines / 8),
                            wheel2: 0, wheel3: 0)
        event?.location = target
        event?.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 0.03)
        // Moving the mouse mid-scroll leaves it with the user.
        if let now = pointerLocation(), hypot(now.x - target.x, now.y - target.y) > 40 {
            fail("You moved the mouse, so I stopped.", "taken_over")
        }
    }
    Thread.sleep(forTimeInterval: 0.12)
    restorePointer(home)
    emit(["success": true])

case "pointer":
    guard let now = pointerLocation() else { fail("I cannot read the pointer.") }
    emit(["success": true, "home": [Double(now.x), Double(now.y)]])

case "title":
    requireTrust()
    guard let pid = number("pid") else { fail("No app was given.") }
    let front = attribute(AXUIElementCreateApplication(pid_t(pid)), kAXFocusedWindowAttribute) as! AXUIElement?
    emit(["success": true, "title": front.map { text($0, kAXTitleAttribute) } ?? ""])

case "glide":
    // Scrolls smoothly for a moment and reports whether the page still moved. With "keep"
    // the pointer stays over the page, so the next call can carry straight on.
    requireTrust()
    guard let pid = number("pid"), let seconds = number("seconds") else { fail("No scroll was given.") }
    let saved = (input["home"] as? [NSNumber]).map { CGPoint(x: $0[0].doubleValue, y: $0[1].doubleValue) }
    if seconds <= 0 {
        restorePointer(saved)
        emit(["success": true])
        break
    }
    AXUIElementSetAttributeValue(AXUIElementCreateApplication(pid_t(pid)), "AXEnhancedUserInterface" as CFString,
                                 kCFBooleanTrue)
    guard let (root, view) = scrollArea(pid: pid_t(pid)) else { fail("I cannot find a page to scroll.") }
    let target = CGPoint(x: view.midX, y: view.midY)
    let continuing = input["continuing"] as? Bool == true
    if continuing, let now = pointerLocation(), hypot(now.x - target.x, now.y - target.y) > 40 {
        fail("You moved the mouse, so I stopped.", "taken_over")
    }
    if !belongs(target, to: pid_t(pid)) { fail("Something else is covering that window.", "covered") }
    if !continuing, !waitStill(number("travel") ?? 0) { fail("You moved the mouse, so I stopped.", "taken_over") }
    guard let home = saved ?? pointerLocation() else { fail("I cannot read the pointer.") }
    let before = landmarks(root, within: view)
    movePointer(to: target)
    Thread.sleep(forTimeInterval: 0.06)
    let up = (input["direction"] as? String) == "up"
    let perTick = max(1, Int32((number("speed") ?? 360) / 60))
    for _ in 0..<Int(min(seconds, 6) * 60) {
        let event = CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: up ? perTick : -perTick,
                            wheel2: 0, wheel3: 0)
        event?.location = target
        event?.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 1.0 / 60)
        if let now = pointerLocation(), hypot(now.x - target.x, now.y - target.y) > 40 {
            fail("You moved the mouse, so I stopped.", "taken_over")
        }
    }
    Thread.sleep(forTimeInterval: 0.35)
    // Scrolling carries things a long way or out of existence; banners stay put and
    // animations only nudge. Headers that never move must not hide a real scroll.
    let travelled = CGFloat(min(80, (number("speed") ?? 360) * seconds * 0.25))
    let shifted = before.filter { item in frame(item.0).map { abs($0.minY - item.1) > travelled } ?? true }.count
    let moved = before.isEmpty || shifted >= 2
    if input["keep"] as? Bool != true { restorePointer(home) }
    emit(["success": true, "moved": moved, "sampled": before.count, "shifted": shifted,
          "home": [Double(home.x), Double(home.y)]])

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
        return ["label": String(best.string.prefix(80)), "cx": Double(box.midX), "cy": Double(1 - box.midY),
                "w": Double(box.width), "h": Double(box.height)]
    }
    emit(["success": true, "lines": lines])

default:
    fail("Unknown command.")
}
