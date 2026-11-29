// What the user sees while JARVIS uses the Mac: lit screen edges, JARVIS's own
// cursor, brackets locking onto the thing it is about to press, and a status bar.
//
// It only draws. Every window ignores the mouse and never takes focus.
// Messages arrive one JSON object per line on standard input; closing the input
// ends the process.
//
//     {"do":"begin","color":"cyan","edge":true,"title":"Calculator","text":"Looking"}
//     {"do":"move","x":10,"y":20,"w":40,"h":24,"duration":0.4,"text":"Clicking 7"}
//     {"do":"press"}   {"do":"type","text":"hi"}   {"do":"key","keys":"⌘ N"}
//     {"do":"scroll","direction":"down"}   {"do":"status","text":"Planning"}
//     {"do":"end","state":"done|ready|waiting|stopped|hide","text":"Done"}
//     {"do":"demo","color":"cyan"}
//
// Positions use the screen's own coordinates: top-left origin of the main display.
import AppKit

// MARK: - Colour

private func rgb(_ hex: UInt32) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 255) / 255, green: CGFloat((hex >> 8) & 255) / 255,
            blue: CGFloat(hex & 255) / 255, alpha: 1)
}

/// The cursor styles the user can choose from.
private let palette: [String: NSColor] = [
    "black": rgb(0x111111), "blue": rgb(0x0654F5), "purple": rgb(0x8322F5), "green": rgb(0x12AC2E),
    "orange": rgb(0xFF7A14), "red": rgb(0xF03448), "yellow": rgb(0xFFC70E), "cyan": rgb(0x02CDE0),
]

private struct Theme {
    var fill: NSColor
    /// What lights the screen: a black cursor needs a light that can be seen.
    var light: NSColor
    var ink: NSColor

    init(_ name: String) {
        let colour = palette[name] ?? palette["cyan"]!
        fill = colour
        light = name == "black" ? rgb(0xC9D6E3) : colour
        let luminance = 0.2126 * colour.redComponent + 0.7152 * colour.greenComponent + 0.0722 * colour.blueComponent
        ink = luminance > 0.5 ? rgb(0x06141A) : .white
    }
}

private let reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
private let easeOut = CAMediaTimingFunction(controlPoints: 0.16, 1, 0.3, 1)

private func animate(_ layer: CALayer, _ path: String, from: Any?, to: Any?, _ duration: Double,
                     delay: Double = 0, timing: CAMediaTimingFunction = easeOut) {
    let animation = CABasicAnimation(keyPath: path)
    animation.fromValue = from
    animation.toValue = to
    animation.duration = duration
    animation.beginTime = delay > 0 ? CACurrentMediaTime() + delay : 0
    animation.fillMode = .backwards
    animation.timingFunction = timing
    layer.add(animation, forKey: path)
}

private func forever(_ layer: CALayer, _ path: String, from: Any, to: Any, _ duration: Double, back: Bool = true) {
    if reduceMotion { return }
    let animation = CABasicAnimation(keyPath: path)
    animation.fromValue = from
    animation.toValue = to
    animation.duration = duration
    animation.autoreverses = back
    animation.repeatCount = .infinity
    animation.timingFunction = CAMediaTimingFunction(name: back ? .easeInEaseOut : .linear)
    animation.isRemovedOnCompletion = false
    layer.add(animation, forKey: "loop.\(path)")
}

private func quietly(_ changes: () -> Void) {
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    changes()
    CATransaction.commit()
}

// MARK: - Windows

/// A clear window that floats above everything and cannot be touched.
private final class Glass: NSPanel {
    let root = CALayer()

    init(frame: NSRect) {
        super.init(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = .screenSaver
        ignoresMouseEvents = true
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        let view = NSView(frame: NSRect(origin: .zero, size: frame.size))
        view.layer = root
        view.wantsLayer = true
        contentView = view
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
}

private func primaryHeight() -> CGFloat { NSScreen.screens.first?.frame.height ?? 0 }
/// Screen coordinates measure down from the top; AppKit measures up from the bottom.
private func flipped(_ point: CGPoint) -> CGPoint { CGPoint(x: point.x, y: primaryHeight() - point.y) }

// MARK: - Edge lighting

private final class EdgeLight {
    let window: Glass
    private let glow = CALayer()
    private let base = CALayer()
    private let sweep = CAGradientLayer()

    init(screen: NSScreen, theme: Theme) {
        window = Glass(frame: screen.frame)
        let bounds = CGRect(origin: .zero, size: screen.frame.size)
        let scale = screen.backingScaleFactor
        glow.frame = bounds
        base.frame = bounds
        glow.addSublayer(base)

        let side = hypot(bounds.width, bounds.height)
        sweep.type = .conic
        sweep.bounds = CGRect(x: 0, y: 0, width: side, height: side)
        sweep.position = CGPoint(x: bounds.midX, y: bounds.midY)
        sweep.startPoint = CGPoint(x: 0.5, y: 0.5)
        sweep.endPoint = CGPoint(x: 0.5, y: 0)
        sweep.locations = [0, 0.09, 0.16, 0.23, 0.5, 0.59, 0.66, 0.73, 1]
        glow.addSublayer(sweep)

        let mask = CALayer()
        mask.frame = bounds
        mask.contentsScale = scale
        mask.contents = EdgeLight.falloff(size: bounds.size, scale: scale)
        glow.mask = mask
        window.root.addSublayer(glow)
        colour(theme.light, duration: 0)
    }

    /// Bright at the very edge, fading to nothing a short way in.
    private static func falloff(size: CGSize, scale: CGFloat) -> CGImage? {
        guard let context = CGContext(
            data: nil, width: Int(size.width * scale), height: Int(size.height * scale), bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        context.scaleBy(x: scale, y: scale)
        context.setLineWidth(1.1)
        let depth = 46
        for step in 0..<depth {
            let alpha = step < 3 ? 1 : pow(1 - CGFloat(step) / CGFloat(depth), 2.6) * 0.8
            let rect = CGRect(origin: .zero, size: size).insetBy(dx: CGFloat(step) + 0.5, dy: CGFloat(step) + 0.5)
            let radius = max(2, 16 - CGFloat(step) * 0.2)
            context.setStrokeColor(CGColor(gray: 1, alpha: alpha))
            context.addPath(CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil))
            context.strokePath()
        }
        return context.makeImage()
    }

    func colour(_ light: NSColor, duration: Double = 0.4) {
        let hot = light.blended(withFraction: 0.65, of: .white) ?? light
        let faint = light.withAlphaComponent(0).cgColor
        CATransaction.begin()
        CATransaction.setAnimationDuration(duration)
        CATransaction.setDisableActions(duration == 0)
        base.backgroundColor = light.withAlphaComponent(0.5).cgColor
        sweep.colors = [faint, light.cgColor, hot.cgColor, light.cgColor, faint, light.cgColor, hot.cgColor,
                        light.cgColor, faint]
        CATransaction.commit()
    }

    func dim(_ quiet: Bool) {
        let level: Float = quiet ? 0.45 : 1
        if window.root.opacity == level { return }
        animate(window.root, "opacity", from: window.root.presentation()?.opacity ?? window.root.opacity, to: level, 0.5)
        quietly { window.root.opacity = level }
    }

    func appear() {
        window.orderFrontRegardless()
        quietly { window.root.opacity = 1 }
        animate(window.root, "opacity", from: 0, to: 1, 0.5)
        if !reduceMotion, let mask = glow.mask {
            // The light closes in from just beyond the screen.
            animate(mask, "transform.scale", from: 1.09, to: 1, 0.8)
        }
        forever(sweep, "transform.rotation.z", from: 0, to: -Double.pi * 2, 5.5, back: false)
        forever(glow, "opacity", from: 1, to: 0.72, 1.7)
    }

    func disappear(_ duration: Double) {
        animate(window.root, "opacity", from: window.root.presentation()?.opacity ?? 1, to: 0, duration)
        quietly { window.root.opacity = 0 }
    }
}

// MARK: - The cursor

private final class Cursor {
    // Wide enough for the name tag and the click rings round the tip.
    private static let size = CGSize(width: 260, height: 140)
    private static let tip = CGPoint(x: 56, y: 84)
    let window = Glass(frame: NSRect(origin: .zero, size: Cursor.size))
    private let body = CALayer()
    private let outline = CAShapeLayer()
    private let face = CAShapeLayer()
    private let tag = CALayer()
    private let label = CATextLayer()
    private var theme: Theme
    private(set) var position = CGPoint.zero
    private var timer: Timer?
    private var tagText = ""

    init(theme: Theme) {
        self.theme = theme
        let path = Cursor.arrow()
        body.bounds = CGRect(origin: .zero, size: Cursor.size)
        body.anchorPoint = CGPoint(x: Cursor.tip.x / Cursor.size.width, y: Cursor.tip.y / Cursor.size.height)
        body.position = Cursor.tip
        for shape in [outline, face] {
            shape.frame = body.bounds
            shape.path = path
            shape.lineJoin = .round
            body.addSublayer(shape)
        }
        outline.fillColor = NSColor.white.cgColor
        outline.strokeColor = NSColor.white.cgColor
        outline.lineWidth = 5.6
        outline.shadowColor = NSColor.black.cgColor
        outline.shadowOpacity = 0.35
        outline.shadowRadius = 5
        outline.shadowOffset = CGSize(width: 0, height: -3)

        tag.cornerRadius = 10
        tag.shadowOpacity = 0.3
        tag.shadowRadius = 5
        tag.shadowOffset = CGSize(width: 0, height: -2)
        label.contentsScale = NSScreen.main?.backingScaleFactor ?? 2
        label.alignmentMode = .center
        tag.addSublayer(label)
        window.root.addSublayer(tag)
        window.root.addSublayer(body)
        apply(theme)
        say("JARVIS")
    }

    /// The rounded arrowhead, with its tip at the hotspot.
    private static func arrow() -> CGPath {
        let scale: CGFloat = 0.148
        func at(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: tip.x + x * scale, y: tip.y - y * scale) }
        let corners: [(CGPoint, CGFloat)] = [
            (at(0, 0), 20), (at(194, 66), 15), (at(112, 107), 9), (at(66, 191), 17),
        ]
        let path = CGMutablePath()
        let first = corners[0].0, last = corners[3].0
        path.move(to: CGPoint(x: (first.x + last.x) / 2, y: (first.y + last.y) / 2))
        for index in 0..<corners.count {
            let (corner, radius) = corners[index]
            path.addArc(tangent1End: corner, tangent2End: corners[(index + 1) % corners.count].0,
                        radius: radius * scale)
        }
        path.closeSubpath()
        return path
    }

    func apply(_ theme: Theme) {
        self.theme = theme
        quietly {
            face.fillColor = theme.fill.cgColor
            tag.backgroundColor = theme.fill.cgColor
        }
        let text = tagText
        tagText = ""
        if !text.isEmpty { say(text) }
    }

    func say(_ text: String) {
        if text == tagText { return }
        tagText = text
        let string = NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 11, weight: .semibold), .foregroundColor: theme.ink, .kern: 0.3])
        let width = min(170, ceil(string.size().width) + 18)
        quietly {
            label.string = string
            label.truncationMode = .end
        }
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.22)
        CATransaction.setAnimationTimingFunction(easeOut)
        tag.frame = CGRect(x: Cursor.tip.x + 22, y: Cursor.tip.y - 46, width: width, height: 20)
        label.frame = CGRect(x: 6, y: 2.5, width: width - 12, height: 15)
        CATransaction.commit()
    }

    private func place(_ point: CGPoint) {
        position = point
        let origin = flipped(point)
        window.setFrameOrigin(CGPoint(x: origin.x - Cursor.tip.x, y: origin.y - Cursor.tip.y))
    }

    func appear(at point: CGPoint) {
        place(point)
        window.orderFrontRegardless()
        quietly { window.root.opacity = 1 }
        animate(window.root, "opacity", from: 0, to: 1, 0.25)
        if !reduceMotion {
            let spring = CASpringAnimation(keyPath: "transform.scale")
            spring.fromValue = 0.3
            spring.toValue = 1
            spring.damping = 13
            spring.stiffness = 220
            spring.duration = spring.settlingDuration
            body.add(spring, forKey: "appear")
        }
        forever(outline, "shadowRadius", from: 5, to: 9, 1.2)
    }

    /// Glide along a gentle arc, leaning into the movement.
    func glide(to target: CGPoint, duration: Double) {
        timer?.invalidate()
        let start = position
        let dx = target.x - start.x, dy = target.y - start.y
        let distance = hypot(dx, dy)
        guard duration > 0.02, distance > 1 else { place(target); return }
        let bulge = reduceMotion ? 0 : min(90, distance * 0.16)
        // Perpendicular to the path, bowing upwards on the screen.
        var normal = CGPoint(x: -dy / distance, y: dx / distance)
        if normal.y > 0 { normal = CGPoint(x: -normal.x, y: -normal.y) }
        let bend = CGPoint(x: (start.x + target.x) / 2 + normal.x * bulge,
                           y: (start.y + target.y) / 2 + normal.y * bulge)
        let lean = reduceMotion ? 0 : max(-0.28, min(0.28, -dx / 1800))
        let began = CACurrentMediaTime()
        let tick = Timer(timeInterval: 1.0 / 120, repeats: true) { [weak self] timer in
            guard let self = self else { return }
            let t = min(1, (CACurrentMediaTime() - began) / duration)
            let e = CGFloat(t < 0.5 ? 4 * t * t * t : 1 - pow(-2 * t + 2, 3) / 2)
            let r = 1 - e
            self.place(CGPoint(x: r * r * start.x + 2 * r * e * bend.x + e * e * target.x,
                               y: r * r * start.y + 2 * r * e * bend.y + e * e * target.y))
            quietly { self.body.transform = CATransform3DMakeRotation(lean * CGFloat(sin(t * .pi)), 0, 0, 1) }
            if t >= 1 { timer.invalidate() }
        }
        RunLoop.main.add(tick, forMode: .common)
        timer = tick
    }

    func press(_ count: Int) {
        for click in 0..<max(1, min(2, count)) {
            let delay = Double(click) * 0.14
            if !reduceMotion {
                animate(body, "transform.scale", from: 0.74, to: 1, 0.34, delay: delay)
            }
            for (index, radius) in [CGFloat(20), 34].enumerated() {
                let ring = CAShapeLayer()
                ring.bounds = CGRect(x: 0, y: 0, width: radius * 2, height: radius * 2)
                ring.position = Cursor.tip
                ring.path = CGPath(ellipseIn: ring.bounds, transform: nil)
                ring.fillColor = index == 0 ? theme.light.withAlphaComponent(0.28).cgColor : nil
                ring.strokeColor = theme.light.cgColor
                ring.lineWidth = index == 0 ? 2.4 : 1.2
                ring.opacity = 0
                window.root.insertSublayer(ring, below: tag)
                let wait = delay + Double(index) * 0.08
                animate(ring, "transform.scale", from: 0.15, to: 1, 0.55, delay: wait)
                animate(ring, "opacity", from: 1, to: 0, 0.55, delay: wait)
                DispatchQueue.main.asyncAfter(deadline: .now() + wait + 0.65) { ring.removeFromSuperlayer() }
            }
        }
    }

    func disappear(_ duration: Double) {
        timer?.invalidate()
        animate(window.root, "opacity", from: window.root.presentation()?.opacity ?? 1, to: 0, duration)
        quietly { window.root.opacity = 0 }
    }
}

// MARK: - Target lock

/// Four brackets that close in round the item about to be used.
private final class Lock {
    private var window: Glass?

    func show(_ box: CGRect, theme: Theme, after delay: Double) {
        clear()
        let margin: CGFloat = 26
        let inner = box.insetBy(dx: -5, dy: -5)
        let outer = inner.insetBy(dx: -margin, dy: -margin)
        let origin = flipped(CGPoint(x: outer.minX, y: outer.maxY))
        let glass = Glass(frame: NSRect(origin: origin, size: outer.size))
        let area = CGRect(x: margin, y: margin, width: inner.width, height: inner.height)

        let wash = CAShapeLayer()
        wash.path = CGPath(roundedRect: area, cornerWidth: 7, cornerHeight: 7, transform: nil)
        wash.fillColor = theme.light.withAlphaComponent(inner.width * inner.height > 40_000 ? 0.04 : 0.12).cgColor
        wash.strokeColor = theme.light.withAlphaComponent(0.45).cgColor
        wash.lineWidth = 1
        glass.root.addSublayer(wash)

        let arm = max(6, min(16, min(area.width, area.height) * 0.35))
        let brackets = CGMutablePath()
        for (corner, sx, sy) in [(CGPoint(x: area.minX, y: area.minY), 1.0, 1.0),
                                 (CGPoint(x: area.maxX, y: area.minY), -1.0, 1.0),
                                 (CGPoint(x: area.minX, y: area.maxY), 1.0, -1.0),
                                 (CGPoint(x: area.maxX, y: area.maxY), -1.0, -1.0)] {
            brackets.move(to: CGPoint(x: corner.x + CGFloat(sx) * arm, y: corner.y))
            brackets.addLine(to: corner)
            brackets.addLine(to: CGPoint(x: corner.x, y: corner.y + CGFloat(sy) * arm))
        }
        let frame = CAShapeLayer()
        frame.bounds = CGRect(origin: .zero, size: outer.size)
        frame.position = CGPoint(x: outer.width / 2, y: outer.height / 2)
        frame.path = brackets
        frame.fillColor = nil
        frame.strokeColor = theme.light.cgColor
        frame.lineWidth = 2.4
        frame.lineCap = .round
        frame.lineJoin = .round
        frame.shadowColor = theme.light.cgColor
        frame.shadowOpacity = 0.9
        frame.shadowRadius = 5
        frame.shadowOffset = .zero
        glass.root.addSublayer(frame)

        glass.orderFrontRegardless()
        let start = max(0, delay - 0.3)
        if !reduceMotion {
            let spread = min(1.6, 1 + 36 / max(inner.width, inner.height))
            animate(frame, "transform.scale", from: spread, to: 1, 0.42, delay: start)
        }
        animate(frame, "opacity", from: 0, to: 1, 0.2, delay: start)
        animate(wash, "opacity", from: 0, to: 1, 0.3, delay: start + 0.15)
        window = glass
    }

    func clear(_ duration: Double = 0.3) {
        guard let glass = window else { return }
        window = nil
        animate(glass.root, "opacity", from: 1, to: 0, duration)
        quietly { glass.root.opacity = 0 }
        DispatchQueue.main.asyncAfter(deadline: .now() + duration + 0.05) { glass.orderOut(nil) }
    }
}

// MARK: - Status bar

private final class Bar {
    private let window = Glass(frame: NSRect(x: 0, y: 0, width: 700, height: 96))
    private let capsule = CALayer()
    private let reactor = CALayer()
    private let ring = CAShapeLayer()
    private let core = CALayer()
    private let heading = CATextLayer()
    private let detail = CATextLayer()
    private let hint = CATextLayer()
    private var title = ""
    private var text = ""
    private var advice = ""
    private var theme: Theme

    init(theme: Theme) {
        self.theme = theme
        capsule.backgroundColor = NSColor(srgbRed: 0.02, green: 0.05, blue: 0.08, alpha: 0.9).cgColor
        capsule.cornerRadius = 25
        capsule.borderWidth = 1
        capsule.shadowOpacity = 0.45
        capsule.shadowRadius = 14
        capsule.shadowOffset = CGSize(width: 0, height: -5)
        reactor.frame = CGRect(x: 12, y: 11, width: 28, height: 28)
        ring.frame = reactor.bounds
        ring.path = CGPath(ellipseIn: reactor.bounds.insetBy(dx: 2, dy: 2), transform: nil)
        ring.fillColor = nil
        ring.lineWidth = 2.6
        ring.lineDashPattern = [5.4, 2.1]
        core.frame = CGRect(x: 9, y: 9, width: 10, height: 10)
        core.cornerRadius = 5
        core.shadowOpacity = 1
        core.shadowRadius = 6
        core.shadowOffset = .zero
        reactor.addSublayer(ring)
        reactor.addSublayer(core)
        capsule.addSublayer(reactor)
        for layer in [heading, detail, hint] {
            layer.contentsScale = NSScreen.main?.backingScaleFactor ?? 2
            layer.truncationMode = .end
            capsule.addSublayer(layer)
        }
        hint.alignmentMode = .right
        window.root.addSublayer(capsule)
    }

    func apply(_ theme: Theme, light: NSColor? = nil) {
        self.theme = theme
        let colour = light ?? theme.light
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.3)
        capsule.borderColor = colour.withAlphaComponent(0.55).cgColor
        ring.strokeColor = colour.cgColor
        core.backgroundColor = (colour.blended(withFraction: 0.55, of: .white) ?? colour).cgColor
        core.shadowColor = colour.cgColor
        CATransaction.commit()
        draw(colour: colour)
    }

    func show(title: String? = nil, text: String? = nil, advice: String? = nil) {
        if let value = title { self.title = value }
        if let value = text, value != self.text {
            self.text = value
            let fade = CATransition()
            fade.type = .push
            fade.subtype = .fromBottom
            fade.duration = reduceMotion ? 0 : 0.24
            fade.timingFunction = easeOut
            detail.add(fade, forKey: "swap")
        }
        if let value = advice { self.advice = value }
        draw(colour: nil)
    }

    private var headingColour: NSColor?

    private func draw(colour: NSColor?) {
        if let colour = colour { headingColour = colour }
        let accent = (headingColour ?? theme.light).blended(withFraction: 0.35, of: .white) ?? theme.light
        let head = NSAttributedString(
            string: title.isEmpty ? "JARVIS" : "JARVIS  ·  \(title.uppercased())",
            attributes: [.font: NSFont.systemFont(ofSize: 9.5, weight: .semibold), .foregroundColor: accent, .kern: 1.4])
        let body = NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 13, weight: .medium), .foregroundColor: NSColor.white])
        let aside = NSAttributedString(string: advice, attributes: [
            .font: NSFont.systemFont(ofSize: 10.5), .foregroundColor: NSColor.white.withAlphaComponent(0.55)])
        let words = min(360, max(ceil(head.size().width), ceil(body.size().width)) + 4)
        let tail = advice.isEmpty ? 0 : ceil(aside.size().width) + 20
        let width = max(230, 52 + words + tail + 20)
        quietly {
            heading.string = head
            detail.string = body
            hint.string = aside
        }
        CATransaction.begin()
        CATransaction.setAnimationDuration(reduceMotion ? 0 : 0.3)
        CATransaction.setAnimationTimingFunction(easeOut)
        capsule.frame = CGRect(x: (700 - width) / 2, y: 28, width: width, height: 50)
        heading.frame = CGRect(x: 52, y: 28, width: width - 68 - tail, height: 13)
        detail.frame = CGRect(x: 52, y: 8, width: width - 68 - tail, height: 18)
        hint.frame = CGRect(x: width - tail - 8, y: 17, width: tail > 0 ? tail - 10 : 0, height: 15)
        CATransaction.commit()
    }

    func appear(on screen: NSScreen) {
        let area = screen.visibleFrame
        window.setFrameOrigin(CGPoint(x: area.midX - 350, y: area.minY - 8))
        if window.isVisible && window.root.opacity > 0 { return }
        window.orderFrontRegardless()
        quietly { window.root.opacity = 1 }
        animate(window.root, "opacity", from: 0, to: 1, 0.35)
        if !reduceMotion { animate(capsule, "transform.translation.y", from: -22, to: 0, 0.55) }
        forever(ring, "transform.rotation.z", from: 0, to: -Double.pi * 2, 4, back: false)
        forever(core, "opacity", from: 1, to: 0.45, 0.9)
    }

    func disappear(_ duration: Double) {
        animate(window.root, "opacity", from: window.root.presentation()?.opacity ?? 1, to: 0, duration)
        if !reduceMotion { animate(capsule, "transform.translation.y", from: 0, to: -14, duration) }
        quietly { window.root.opacity = 0 }
    }

    func close() { window.orderOut(nil) }
}

// MARK: - The whole display

private final class Overlay {
    private var theme = Theme("cyan")
    private var edges: [EdgeLight] = []
    private var wantsEdge = true
    private var cursor: Cursor?
    private let lock = Lock()
    private var bar: Bar?
    private var visible = false
    /// Bumped by every message, so an earlier delayed hide cannot cut a new task short.
    private var generation = 0
    private var activity: NSObjectProtocol?

    private func screen(at point: CGPoint) -> NSScreen {
        let spot = flipped(point)
        return NSScreen.screens.first { $0.frame.contains(spot) } ?? NSScreen.screens[0]
    }

    private func mouse() -> CGPoint { flipped(NSEvent.mouseLocation) }

    private func later(_ seconds: Double, _ work: @escaping () -> Void) {
        let current = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
            if self?.generation == current { work() }
        }
    }

    private func wake(colour: String?, edge: Bool?) {
        let wanted = edge ?? wantsEdge
        if let name = colour { theme = Theme(name) }
        if visible && wanted == wantsEdge {
            edges.forEach { $0.dim(false) }
            edges.forEach { $0.colour(theme.light) }
            cursor?.apply(theme)
            bar?.apply(theme, light: theme.light)
            return
        }
        hide(0)
        wantsEdge = wanted
        visible = true
        // Keep timers prompt although this process is never in front.
        activity = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                                         reason: "Showing screen control")
        if wantsEdge {
            edges = NSScreen.screens.map { EdgeLight(screen: $0, theme: theme) }
            edges.forEach { $0.appear() }
        }
        let start = mouse()
        let pointer = Cursor(theme: theme)
        pointer.appear(at: CGPoint(x: start.x + 18, y: start.y + 18))
        cursor = pointer
        let status = Bar(theme: theme)
        status.apply(theme, light: theme.light)
        status.appear(on: screen(at: start))
        bar = status
    }

    private func hide(_ duration: Double) {
        if !visible { return }
        visible = false
        let oldEdges = edges, oldCursor = cursor, oldBar = bar
        edges = []
        cursor = nil
        bar = nil
        lock.clear(duration)
        oldEdges.forEach { $0.disappear(duration) }
        oldCursor?.disappear(duration)
        oldBar?.disappear(duration)
        DispatchQueue.main.asyncAfter(deadline: .now() + duration + 0.05) {
            oldEdges.forEach { $0.window.orderOut(nil) }
            oldCursor?.window.orderOut(nil)
            oldBar?.close()
        }
        if let token = activity { ProcessInfo.processInfo.endActivity(token) }
        activity = nil
    }

    func handle(_ message: [String: Any]) {
        guard let action = message["do"] as? String else { return }
        generation += 1
        if action == "demo" { demo(message["color"] as? String, edge: message["edge"] as? Bool); return }
        perform(action, message)
    }

    private func perform(_ action: String, _ message: [String: Any]) {
        func value(_ key: String) -> Double? { (message[key] as? NSNumber)?.doubleValue }
        let text = message["text"] as? String
        if action == "end" {
            end(message["state"] as? String ?? "done", text: text)
            return
        }
        wake(colour: message["color"] as? String, edge: message["edge"] as? Bool)
        switch action {
        case "begin":
            bar?.show(title: message["title"] as? String ?? "", text: text ?? "Starting", advice: "")
            cursor?.say("JARVIS")
        case "status":
            bar?.show(title: message["title"] as? String, text: text, advice: "")
            cursor?.say("JARVIS")
            lock.clear()
        case "move":
            guard let x = value("x"), let y = value("y") else { return }
            let target = CGPoint(x: x, y: y)
            let duration = value("duration") ?? 0.4
            if let w = value("w"), let h = value("h"), w > 3, h > 3 {
                lock.show(CGRect(x: x - w / 2, y: y - h / 2, width: w, height: h), theme: theme, after: duration)
            } else {
                lock.clear()
            }
            bar?.appear(on: screen(at: target))
            bar?.show(title: message["title"] as? String, text: text, advice: "Move your mouse to stop")
            cursor?.say("JARVIS")
            cursor?.glide(to: target, duration: duration)
        case "press":
            cursor?.press(Int(value("count") ?? 1))
            later(0.28) { [weak self] in self?.lock.clear() }
        case "type":
            lock.clear()
            cursor?.say("typing…")
            bar?.show(title: message["title"] as? String, text: text, advice: "Switch apps to stop")
        case "key":
            lock.clear()
            cursor?.say(message["keys"] as? String ?? "JARVIS")
            cursor?.press(1)
            bar?.show(title: message["title"] as? String, text: text, advice: "")
        case "scroll":
            let down = (message["direction"] as? String ?? "down") != "up" && message["direction"] as? String != "top"
            cursor?.say(down ? "↓ scrolling" : "↑ scrolling")
            bar?.show(title: message["title"] as? String, text: text, advice: "Move your mouse to stop")
        default:
            break
        }
        // If whoever is driving goes quiet, do not stay on screen for ever.
        later(30) { [weak self] in self?.hide(0.6) }
    }

    private func end(_ state: String, text: String?) {
        if !visible { return }
        if state == "hide" { hide(0.35); return }
        if state == "ready" {
            // Between spoken steps: stay on, dimmed, while the next one is awaited.
            lock.clear()
            edges.forEach { $0.dim(true) }
            edges.forEach { $0.colour(theme.light) }
            bar?.apply(theme, light: theme.light)
            bar?.show(text: text ?? "Listening for your next step", advice: "Say “stop” or “that’s all”")
            cursor?.say("JARVIS")
            later(60) { [weak self] in self?.hide(0.7) }
            return
        }
        let light: NSColor
        let words: String
        let linger: Double
        switch state {
        case "waiting": (light, words, linger) = (rgb(0xFFB020), "Waiting for your go-ahead", 14)
        case "stopped": (light, words, linger) = (rgb(0xFF4D5E), "Stopped", 1.9)
        default: (light, words, linger) = (rgb(0x2FE08A), "Done", 1.2)
        }
        lock.clear()
        edges.forEach { $0.colour(light) }
        bar?.apply(theme, light: light)
        bar?.show(text: text ?? words, advice: state == "waiting" ? "Say “Jarvis confirm” or “cancel”" : "")
        cursor?.say("JARVIS")
        later(linger) { [weak self] in self?.hide(0.7) }
    }

    /// A rehearsal that touches nothing, for choosing a colour.
    private func demo(_ colour: String?, edge: Bool?) {
        hide(0)
        let area = NSScreen.screens[0].frame
        let centre = CGPoint(x: area.width / 2, y: area.height / 2)
        let first = CGPoint(x: centre.x - 230, y: centre.y - 110)
        let second = CGPoint(x: centre.x + 210, y: centre.y - 20)
        let third = CGPoint(x: centre.x - 40, y: centre.y + 130)
        func spot(_ p: CGPoint, _ w: Double, _ h: Double, _ text: String) -> [String: Any] {
            ["x": Double(p.x), "y": Double(p.y), "w": w, "h": h, "duration": 0.65, "text": text]
        }
        var opening: [String: Any] = ["title": "Preview", "text": "Taking a look"]
        opening["color"] = colour
        opening["edge"] = edge
        let script: [(Double, String, [String: Any])] = [
            (0.0, "begin", opening),
            (0.9, "move", spot(first, 120, 36, "Moving to a button")),
            (1.65, "press", [:]),
            (2.35, "move", spot(second, 220, 40, "Selecting a text box")),
            (3.1, "press", [:]),
            (3.5, "type", ["text": "Typing a few words"]),
            (4.7, "key", ["keys": "⌘ S", "text": "Pressing command S"]),
            (5.6, "move", spot(third, 52, 52, "One more click")),
            (6.35, "press", [:]),
            (7.1, "end", ["state": "done", "text": "That was a preview. Nothing was touched."]),
        ]
        for (delay, action, message) in script {
            later(delay) { [weak self] in self?.perform(action, message) }
        }
    }
}

func runOverlay() -> Never {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let overlay = Overlay()
    let reader = Thread {
        while let line = readLine() {
            guard let message = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any]
            else { continue }
            DispatchQueue.main.async { overlay.handle(message) }
        }
        DispatchQueue.main.async { exit(0) }
    }
    reader.start()
    app.run()
    exit(0)
}
