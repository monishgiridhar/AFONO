"""
tools.homepage_template
-----------------------
Landing page template for AFONO, faithfully implementing the Google Stitch design reference.
Serves as the root presentation layer ('/') directing users to the working communication interface ('/app').
"""

HOMEPAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8"/>
    <meta content="width=device-width, initial-scale=1.0" name="viewport"/>
    <title>AFONO — Communication Beyond Words</title>
    
    <!-- Fonts: Newsreader (Editorial Serif) & Hanken Grotesk (Humanist Sans) -->
    <link rel="preconnect" href="https://fonts.googleapis.com"/>
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin=""/>
    <link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:ital,wght@0,300..800;1,300..800&family=Newsreader:ital,opsz,wght@0,6..72,200..800;1,6..72,200..800&display=swap" rel="stylesheet"/>
    <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap" rel="stylesheet"/>
    
    <!-- Tailwind CSS with Stitch Design System Tokens -->
    <script src="https://cdn.tailwindcss.com"></script>
    <script>
        tailwind.config = {
            darkMode: "class",
            theme: {
                extend: {
                    colors: {
                        "surface": "#fcf8fc",
                        "surface-dim": "#ddd9dd",
                        "surface-bright": "#fcf8fc",
                        "surface-container-lowest": "#ffffff",
                        "surface-container-low": "#f7f2f6",
                        "surface-container": "#f1edf0",
                        "surface-container-high": "#ebe7eb",
                        "surface-container-highest": "#e5e1e5",
                        "on-surface": "#1c1b1e",
                        "on-surface-variant": "#484556",
                        "primary": "#4000d1",
                        "primary-container": "#5833ea",
                        "on-primary": "#ffffff",
                        "secondary": "#643ad7",
                        "secondary-fixed": "#e7deff",
                        "outline-variant": "#c9c4d9",
                        "outline": "#787587"
                    },
                    fontFamily: {
                        display: ["Newsreader", "Georgia", "serif"],
                        headline: ["Newsreader", "Georgia", "serif"],
                        body: ["Hanken Grotesk", "system-ui", "-apple-system", "sans-serif"]
                    }
                }
            }
        };
    </script>
    
    <style>
        :root {
            --surface: #fcf8fc;
            --on-surface: #1c1b1e;
            --on-surface-variant: #484556;
            --primary: #4000d1;
            --primary-container: #5833ea;
            --secondary-fixed: #e7deff;
            --surface-container-lowest: #ffffff;
            --surface-container-low: #f7f2f6;
            --surface-container: #f1edf0;
            --surface-container-high: #ebe7eb;
            --outline-variant: #c9c4d9;
        }

        html {
            scroll-behavior: smooth;
        }
        
        body {
            background-color: var(--surface);
            color: var(--on-surface);
            font-family: 'Hanken Grotesk', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 0;
            padding: 0;
            -webkit-font-smoothing: antialiased;
        }

        .font-display {
            font-family: 'Newsreader', Georgia, serif;
        }

        /* Material Icons sizing fallback */
        .material-symbols-outlined {
            font-family: 'Material Symbols Outlined';
            font-weight: normal;
            font-style: normal;
            font-size: 20px;
            line-height: 1;
            letter-spacing: normal;
            text-transform: none;
            display: inline-block;
            white-space: nowrap;
            word-wrap: normal;
            direction: ltr;
            -webkit-font-feature-settings: 'liga';
            -webkit-font-smoothing: antialiased;
        }

        /* Smooth subtle card hover */
        .feature-card {
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .feature-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px -5px rgba(64, 0, 209, 0.08);
        }

        /* Hero Graphic Ambient Canvas */
        .hero-mesh-bg {
            background: radial-gradient(circle at 75% 25%, rgba(231, 222, 255, 0.7) 0%, rgba(252, 248, 252, 0.3) 70%);
        }
    </style>
</head>
<body class="bg-surface text-on-surface antialiased selection:bg-secondary-fixed selection:text-primary">

    <!-- Sticky Navigation Header -->
    <header class="fixed top-0 left-0 right-0 z-50 bg-surface/90 backdrop-blur-xl border-b border-surface-container-high/60 shadow-[0_1px_12px_rgba(43,42,45,0.03)]">
        <div class="h-20 max-w-7xl mx-auto px-6 lg:px-12 flex items-center justify-between gap-4">
            <!-- Brand Logo -->
            <div class="flex items-center gap-3 shrink-0">
                <a class="flex items-center gap-2.5 text-decoration-none group" href="/">
                    <span class="font-display text-2xl lg:text-3xl font-bold tracking-tight text-on-surface">AFONO</span>
                    <span class="inline-flex items-center px-2.5 py-0.5 rounded-full bg-surface-container-high text-primary text-xs font-semibold tracking-wide">Research Prototype</span>
                </a>
            </div>

            <!-- Nav Links -->
            <nav class="hidden md:flex items-center gap-6 lg:gap-8 text-sm font-medium text-on-surface-variant">
                <a class="hover:text-primary transition-colors duration-150" href="#pipeline">How It Works</a>
                <a class="hover:text-primary transition-colors duration-150" href="#features">Features</a>
                <a class="hover:text-primary transition-colors duration-150" href="#comparison">Ambiguity Demo</a>
                <a class="hover:text-primary transition-colors duration-150" href="#research">Validation</a>
                <a class="hover:text-primary transition-colors duration-150" href="#roadmap">Future Scope</a>
            </nav>

            <!-- Nav Action Buttons -->
            <div class="flex items-center gap-3 shrink-0">
                <a class="hidden sm:inline-flex items-center px-4 py-2 rounded-lg bg-surface-container-lowest text-on-surface text-sm font-semibold border border-outline-variant/40 hover:bg-surface-container transition-colors shadow-sm" href="/app">
                    Experience Demo
                </a>
                <a class="inline-flex items-center px-5 py-2.5 rounded-lg bg-primary text-on-primary text-sm font-semibold shadow-[0_4px_16px_rgba(64,0,209,0.2)] hover:bg-secondary transition-all" href="/app">
                    Try AFONO
                </a>
            </div>
        </div>
    </header>

    <!-- Main Content Stream -->
    <main class="w-full pt-20 bg-surface min-h-screen">
        <div class="flex flex-col w-full">

            <!-- 1. HERO SECTION -->
            <section class="relative w-full overflow-hidden px-6 lg:px-12 py-12 md:py-20 max-w-7xl mx-auto hero-mesh-bg">
                <!-- Ambient blur backdrop circles -->
                <div class="absolute top-10 right-1/4 w-96 h-96 rounded-full bg-secondary-fixed/40 blur-3xl -z-10 pointer-events-none"></div>
                <div class="absolute bottom-10 left-10 w-80 h-80 rounded-full bg-surface-container-high/60 blur-2xl -z-10 pointer-events-none"></div>

                <div class="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-14 items-center">
                    
                    <!-- Left: Editorial Headline & Copy -->
                    <div class="lg:col-span-6 flex flex-col space-y-6">
                        <!-- Eyebrow Badge -->
                        <div class="inline-flex items-center gap-2 self-start px-3.5 py-1.5 rounded-full bg-surface-container-low border border-outline-variant/40 shadow-sm">
                            <span class="w-2 h-2 rounded-full bg-primary animate-pulse"></span>
                            <span class="text-xs font-semibold tracking-wide text-on-surface-variant uppercase">
                                Real-Time ISL Prototype • Research Validation
                            </span>
                        </div>

                        <!-- Main Heading -->
                        <h1 class="font-display text-4xl sm:text-5xl lg:text-6xl text-on-surface tracking-tight leading-[1.08] font-normal">
                            Communication <br/>
                            <span class="italic font-normal text-primary">beyond words.</span>
                        </h1>

                        <!-- Description Paragraph -->
                        <p class="text-base sm:text-lg text-on-surface-variant leading-relaxed max-w-xl">
                            AFONO is a real-time communication prototype that connects Indian Sign Language recognition with text and speech, helping signing and hearing users communicate more naturally.
                        </p>

                        <!-- CTA Row -->
                        <div class="flex flex-wrap items-center gap-4 pt-2">
                            <a class="inline-flex items-center gap-2.5 px-6 py-3.5 rounded-lg bg-primary text-on-primary font-semibold text-sm shadow-md hover:bg-secondary transition-all group" href="/app">
                                <span>Try AFONO</span>
                                <span class="material-symbols-outlined text-[18px] group-hover:translate-x-0.5 transition-transform">arrow_forward</span>
                            </a>
                            <a class="inline-flex items-center gap-2 px-5 py-3.5 rounded-lg bg-surface-container-lowest text-on-surface font-semibold text-sm border border-outline-variant/40 shadow-sm hover:bg-surface-container transition-all" href="#pipeline">
                                <span class="material-symbols-outlined text-primary text-[20px]">explore</span>
                                <span>How It Works</span>
                            </a>
                        </div>

                        <!-- Hero Facts / Badges -->
                        <div class="pt-4 flex flex-wrap items-center gap-y-2 gap-x-5 text-on-surface-variant text-xs font-medium border-t border-surface-container-high/60">
                            <div class="flex items-center gap-1.5">
                                <span class="material-symbols-outlined text-[17px] text-primary">category</span>
                                <span class="font-semibold text-on-surface">11 Supported ISL Classes</span>
                            </div>
                            <span class="hidden sm:inline opacity-30">•</span>
                            <div class="flex items-center gap-1.5">
                                <span class="material-symbols-outlined text-[17px] text-primary">memory</span>
                                <span>MediaPipe Holistic + V3 LSTM</span>
                            </div>
                            <span class="hidden sm:inline opacity-30">•</span>
                            <div class="flex items-center gap-1.5">
                                <span class="material-symbols-outlined text-[17px] text-primary">speed</span>
                                <span>Real-Time ~26–28 FPS</span>
                            </div>
                        </div>
                    </div>

                    <!-- Right: Hero Visual Demonstration Container -->
                    <div class="lg:col-span-6 relative">
                        <div class="relative rounded-2xl overflow-hidden shadow-xl bg-surface-container-lowest p-3 border border-outline-variant/30">
                            
                            <!-- Hero Demonstration Canvas Visual -->
                            <div class="relative w-full h-[400px] sm:h-[460px] md:h-[480px] rounded-xl overflow-hidden bg-gradient-to-br from-[#2d1b4e] via-[#1a1230] to-[#0d0718] flex items-center justify-center">
                                
                                <!-- Aesthetic Skeletal Hand Pose Graphic (Local SVG - Zero External Dependency) -->
                                <svg class="w-full h-full object-cover opacity-90" viewBox="0 0 540 480" fill="none" xmlns="http://www.w3.org/2000/svg">
                                    <defs>
                                        <radialGradient id="meshGrad" cx="50%" cy="50%" r="50%">
                                            <stop offset="0%" stop-color="#7e57f2" stop-opacity="0.35"/>
                                            <stop offset="100%" stop-color="#4000d1" stop-opacity="0"/>
                                        </radialGradient>
                                        <linearGradient id="boneGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                                            <stop offset="0%" stop-color="#38bdf8"/>
                                            <stop offset="100%" stop-color="#c084fc"/>
                                        </linearGradient>
                                    </defs>
                                    
                                    <!-- Ambient Glow -->
                                    <circle cx="270" cy="220" r="180" fill="url(#meshGrad)"/>

                                    <!-- Stylized Signer Silhouette -->
                                    <path d="M270,110 C290,110 305,125 305,145 C305,165 290,180 270,180 C250,180 235,165 235,145 C235,125 250,110 270,110 Z" fill="#4c3870" opacity="0.6"/>
                                    <path d="M210,230 C220,195 245,188 270,188 C295,188 320,195 330,230 L350,330 L190,330 Z" fill="#362554" opacity="0.5"/>

                                    <!-- Pose Landmarks: Shoulders & Arms -->
                                    <line x1="215" y1="230" x2="325" y2="230" stroke="url(#boneGrad)" stroke-width="2.5" opacity="0.8"/>
                                    <line x1="215" y1="230" x2="185" y2="290" stroke="url(#boneGrad)" stroke-width="2.5" opacity="0.8"/>
                                    <line x1="185" y1="290" x2="225" y2="280" stroke="url(#boneGrad)" stroke-width="2.5" opacity="0.8"/>
                                    <line x1="325" y1="230" x2="355" y2="290" stroke="url(#boneGrad)" stroke-width="2.5" opacity="0.8"/>
                                    <line x1="355" y1="290" x2="315" y2="280" stroke="url(#boneGrad)" stroke-width="2.5" opacity="0.8"/>

                                    <!-- Hand Gesture Bones (Thank You / Flat Hand Pose from Chin Forward) -->
                                    <g transform="translate(200, 190)">
                                        <!-- Wrist -->
                                        <circle cx="70" cy="90" r="4.5" fill="#38bdf8"/>
                                        <!-- Palm Lines -->
                                        <line x1="70" y1="90" x2="50" y2="60" stroke="#38bdf8" stroke-width="2"/>
                                        <line x1="70" y1="90" x2="65" y2="50" stroke="#38bdf8" stroke-width="2"/>
                                        <line x1="70" y1="90" x2="80" y2="50" stroke="#38bdf8" stroke-width="2"/>
                                        <line x1="70" y1="90" x2="95" y2="55" stroke="#38bdf8" stroke-width="2"/>
                                        
                                        <!-- Fingers -->
                                        <line x1="50" y1="60" x2="40" y2="35" stroke="#c084fc" stroke-width="2"/>
                                        <line x1="40" y1="35" x2="35" y2="20" stroke="#c084fc" stroke-width="2"/>
                                        <circle cx="35" cy="20" r="3.5" fill="#38bdf8"/>

                                        <line x1="65" y1="50" x2="60" y2="25" stroke="#c084fc" stroke-width="2"/>
                                        <line x1="60" y1="25" x2="58" y2="10" stroke="#c084fc" stroke-width="2"/>
                                        <circle cx="58" cy="10" r="3.5" fill="#38bdf8"/>

                                        <line x1="80" y1="50" x2="80" y2="22" stroke="#c084fc" stroke-width="2"/>
                                        <line x1="80" y1="22" x2="80" y2="8" stroke="#c084fc" stroke-width="2"/>
                                        <circle cx="80" cy="8" r="3.5" fill="#38bdf8"/>

                                        <line x1="95" y1="55" x2="98" y2="30" stroke="#c084fc" stroke-width="2"/>
                                        <line x1="98" y1="30" x2="100" y2="18" stroke="#c084fc" stroke-width="2"/>
                                        <circle cx="100" cy="18" r="3.5" fill="#38bdf8"/>

                                        <!-- Joints -->
                                        <circle cx="50" cy="60" r="3" fill="#a855f7"/>
                                        <circle cx="65" cy="50" r="3" fill="#a855f7"/>
                                        <circle cx="80" cy="50" r="3" fill="#a855f7"/>
                                        <circle cx="95" cy="55" r="3" fill="#a855f7"/>
                                    </g>

                                    <!-- Landmark Nodes -->
                                    <circle cx="215" cy="230" r="4.5" fill="#38bdf8"/>
                                    <circle cx="325" cy="230" r="4.5" fill="#38bdf8"/>
                                    <circle cx="185" cy="290" r="4" fill="#818cf8"/>
                                    <circle cx="355" cy="290" r="4" fill="#818cf8"/>
                                    <circle cx="270" cy="188" r="4" fill="#38bdf8"/>
                                </svg>

                                <!-- Live Spatial Tracking Overlay Vignette -->
                                <div class="absolute inset-0 bg-gradient-to-t from-black/85 via-black/20 to-transparent flex flex-col justify-between p-5 pointer-events-none">
                                    <!-- Top Tracking Badge -->
                                    <div class="flex items-center justify-between">
                                        <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-surface-container-lowest/90 backdrop-blur-md shadow-sm">
                                            <span class="w-2 h-2 rounded-full bg-primary animate-ping"></span>
                                            <span class="text-xs text-on-surface font-bold uppercase tracking-wider">● LIVE RECOGNITION (26–28 FPS)</span>
                                        </div>
                                        <div class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/20 text-white backdrop-blur-sm text-xs font-medium">
                                            <span class="material-symbols-outlined text-[15px]">videocam</span>
                                            <span>Webcam Feed</span>
                                        </div>
                                    </div>

                                    <!-- Bottom Active Sign Spatial Vector Info -->
                                    <div class="text-white space-y-2.5">
                                        <div class="flex items-center gap-2 text-xs font-mono tracking-tight">
                                            <span class="px-2.5 py-1 rounded-md bg-primary text-white font-bold">RECOGNIZED: Thank you</span>
                                            <span class="bg-black/40 px-2 py-0.5 rounded text-white/90">CONFIDENCE: 94.2%</span>
                                        </div>
                                        
                                        <!-- Candidates Row -->
                                        <div class="flex flex-wrap items-center gap-1.5 text-xs text-white/90">
                                            <span class="font-medium text-white/70">Top Candidates:</span>
                                            <span class="px-2 py-0.5 rounded bg-white/20 backdrop-blur-sm font-semibold">Thank you (94%)</span>
                                            <span class="px-2 py-0.5 rounded bg-white/10 backdrop-blur-sm">Hello (4%)</span>
                                            <span class="px-2 py-0.5 rounded bg-white/10 backdrop-blur-sm">Wait (2%)</span>
                                        </div>
                                        
                                        <!-- Spoken Audio Feedback -->
                                        <div class="pt-1 flex items-center gap-2">
                                            <span class="material-symbols-outlined text-secondary-fixed text-[18px]">volume_up</span>
                                            <p class="text-base text-white font-medium drop-shadow-sm">
                                                "Thank you" <span class="text-xs font-normal text-secondary-fixed">→ Spoken Audio Output</span>
                                            </p>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <!-- Floating Pipeline Summary Card -->
                            <div class="mt-3 bg-surface-container-low rounded-xl p-3.5 border border-outline-variant/30 flex flex-col gap-2.5">
                                <div class="flex items-center justify-between text-xs">
                                    <span class="uppercase tracking-wider text-on-surface-variant font-bold">Linguistic Flow Status</span>
                                    <div class="flex items-center gap-1.5 font-semibold text-primary">
                                        <span class="w-1.5 h-1.5 rounded-full bg-primary"></span>
                                        <span>Real-Time Inference</span>
                                    </div>
                                </div>
                                <div class="grid grid-cols-3 gap-2 text-center text-xs">
                                    <div class="p-2 rounded-lg bg-surface-container-lowest border border-outline-variant/30">
                                        <p class="text-[11px] text-on-surface-variant">Input</p>
                                        <p class="text-on-surface font-bold mt-0.5">Holistic 258 Features</p>
                                    </div>
                                    <div class="p-2 rounded-lg bg-surface-container-lowest border border-outline-variant/30">
                                        <p class="text-[11px] text-on-surface-variant">Model</p>
                                        <p class="text-primary font-bold mt-0.5">V3 LSTM (30 Frames)</p>
                                    </div>
                                    <div class="p-2 rounded-lg bg-surface-container-lowest border border-outline-variant/30">
                                        <p class="text-[11px] text-on-surface-variant">Mode</p>
                                        <p class="text-on-surface font-bold mt-0.5">Continuous Stream</p>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 2. HUMAN-CENTERED DESIGN -->
            <section class="w-full bg-surface-container-lowest py-20 px-6 lg:px-12 border-y border-surface-container-high/60">
                <div class="max-w-5xl mx-auto flex flex-col space-y-12">
                    <div class="flex flex-col space-y-3 text-center items-center">
                        <span class="px-3 py-1 rounded-full bg-surface-container text-xs font-semibold text-primary tracking-wider uppercase">
                            HUMAN-CENTERED DESIGN
                        </span>
                        <h2 class="font-display text-3xl sm:text-4xl text-on-surface max-w-2xl font-normal">
                            Bridging communication without compromising dignity.
                        </h2>
                    </div>

                    <div class="grid grid-cols-1 md:grid-cols-2 gap-8 items-stretch">
                        <!-- Challenge Card -->
                        <div class="p-8 rounded-2xl bg-surface-container-low border border-outline-variant/30 flex flex-col justify-between space-y-6">
                            <div class="space-y-4">
                                <div class="w-12 h-12 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                    <span class="material-symbols-outlined text-[26px]">motion_photos_off</span>
                                </div>
                                <h3 class="font-display text-2xl text-on-surface font-medium">The Challenge of Sign Recognition</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    Capturing continuous sign gestures requires temporal awareness. Static frame snapshots fail to capture the movement, transitions, and timing inherent in natural signing.
                                </p>
                            </div>
                            <div class="p-4 rounded-xl bg-surface-container-lowest border border-outline-variant/30">
                                <p class="text-[11px] text-on-surface-variant mb-1 font-semibold uppercase tracking-wider">Static Analysis Limitation</p>
                                <p class="text-xs text-on-surface-variant">Single static frames miss key gesture preparation, hold, and release phases.</p>
                            </div>
                        </div>

                        <!-- Approach Card -->
                        <div class="p-8 rounded-2xl bg-secondary-fixed/30 border border-outline-variant/30 flex flex-col justify-between space-y-6">
                            <div class="space-y-4">
                                <div class="w-12 h-12 rounded-xl bg-primary text-on-primary flex items-center justify-center shadow-sm">
                                    <span class="material-symbols-outlined text-[26px]">timeline</span>
                                </div>
                                <h3 class="font-display text-2xl text-on-surface font-medium">How AFONO Approaches Recognition</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    AFONO analyzes normalized 30-frame temporal sequences using upper-body landmark extraction and an LSTM neural network, providing continuous gesture recognition with candidate suggestions when uncertain.
                                </p>
                            </div>
                            <div class="p-4 rounded-xl bg-surface-container-lowest shadow-sm border border-outline-variant/30">
                                <p class="text-[11px] text-primary mb-1 font-semibold uppercase tracking-wider">Temporal Sequence Modeling</p>
                                <p class="text-xs text-on-surface font-medium">30-frame sliding window captures gesture trajectory and dynamic flow.</p>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 3. HOW IT WORKS (FOUR-STEP RECOGNITION PIPELINE) -->
            <section class="w-full py-20 px-6 lg:px-12 max-w-7xl mx-auto" id="pipeline">
                <div class="flex flex-col space-y-14">
                    <div class="text-center max-w-2xl mx-auto space-y-3">
                        <span class="px-3 py-1 rounded-full bg-secondary-fixed text-primary text-xs uppercase font-semibold tracking-wider">RECOGNITION PIPELINE</span>
                        <h2 class="font-display text-3xl sm:text-4xl text-on-surface font-normal">Designed around natural human movement</h2>
                        <p class="text-base text-on-surface-variant">Standard webcam input with landmark-based temporal modeling.</p>
                    </div>

                    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                        <!-- Step 01 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-5 feature-card">
                            <div class="flex items-center justify-between">
                                <span class="font-display text-4xl text-primary font-light">01</span>
                                <div class="w-10 h-10 rounded-full bg-surface-container flex items-center justify-center text-primary">
                                    <span class="material-symbols-outlined text-[20px]">videocam</span>
                                </div>
                            </div>
                            <div class="space-y-2">
                                <h3 class="text-xl font-bold text-on-surface">Capture</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    MediaPipe Holistic extracts body and hand landmarks from the webcam.
                                </p>
                            </div>
                            <div class="pt-3 mt-auto">
                                <div class="p-3 rounded-xl bg-surface-container-low flex items-center gap-2 text-xs text-on-surface-variant font-medium">
                                    <span class="material-symbols-outlined text-primary text-[16px]">accessibility_new</span>
                                    <span>258 features: Pose 132 + Hands 126</span>
                                </div>
                            </div>
                        </div>

                        <!-- Step 02 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-5 feature-card">
                            <div class="flex items-center justify-between">
                                <span class="font-display text-4xl text-primary font-light">02</span>
                                <div class="w-10 h-10 rounded-full bg-surface-container flex items-center justify-center text-primary">
                                    <span class="material-symbols-outlined text-[20px]">psychology</span>
                                </div>
                            </div>
                            <div class="space-y-2">
                                <h3 class="text-xl font-bold text-on-surface">Understand</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    A temporal LSTM analyzes 30-frame sequences to recognize supported ISL gestures.
                                </p>
                            </div>
                            <div class="pt-3 mt-auto">
                                <div class="p-3 rounded-xl bg-surface-container-low flex items-center gap-2 text-xs text-on-surface-variant font-medium">
                                    <span class="material-symbols-outlined text-primary text-[16px]">model_training</span>
                                    <span>V3 model trained across sequences</span>
                                </div>
                            </div>
                        </div>

                        <!-- Step 03 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-5 feature-card">
                            <div class="flex items-center justify-between">
                                <span class="font-display text-4xl text-primary font-light">03</span>
                                <div class="w-10 h-10 rounded-full bg-surface-container flex items-center justify-center text-primary">
                                    <span class="material-symbols-outlined text-[20px]">tune</span>
                                </div>
                            </div>
                            <div class="space-y-2">
                                <h3 class="text-xl font-bold text-on-surface">Stabilize</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    Temporal stability and confidence checks help reduce noisy or uncertain predictions.
                                </p>
                            </div>
                            <div class="pt-3 mt-auto">
                                <div class="p-3 rounded-xl bg-surface-container-low flex items-center gap-2 text-xs text-on-surface-variant font-medium">
                                    <span class="material-symbols-outlined text-primary text-[16px]">verified</span>
                                    <span>Candidate commitment for edge cases</span>
                                </div>
                            </div>
                        </div>

                        <!-- Step 04 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-5 feature-card">
                            <div class="flex items-center justify-between">
                                <span class="font-display text-4xl text-primary font-light">04</span>
                                <div class="w-10 h-10 rounded-full bg-surface-container flex items-center justify-center text-primary">
                                    <span class="material-symbols-outlined text-[20px]">record_voice_over</span>
                                </div>
                            </div>
                            <div class="space-y-2">
                                <h3 class="text-xl font-bold text-on-surface">Communicate</h3>
                                <p class="text-sm text-on-surface-variant leading-relaxed">
                                    Recognized messages can be presented as text or supported phrases and spoken aloud.
                                </p>
                            </div>
                            <div class="pt-3 mt-auto">
                                <div class="p-3 rounded-xl bg-surface-container-low flex items-center gap-2 text-xs text-on-surface-variant font-medium">
                                    <span class="material-symbols-outlined text-primary text-[16px]">sync_alt</span>
                                    <span>Two-way interface with STT &amp; TTS</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 4. CORE PROTOTYPE CAPABILITIES (FEATURES) -->
            <section class="w-full bg-surface-container-low py-20 px-6 lg:px-12 border-t border-surface-container-high/60" id="features">
                <div class="max-w-7xl mx-auto flex flex-col space-y-12">
                    <div class="flex flex-col md:flex-row md:items-end justify-between gap-6">
                        <div class="space-y-2 max-w-xl">
                            <span class="text-xs uppercase tracking-wider text-primary font-semibold">Core Prototype Capabilities</span>
                            <h2 class="font-display text-3xl sm:text-4xl text-on-surface font-normal">Engineered for practical communication</h2>
                        </div>
                        <p class="text-sm text-on-surface-variant max-w-md">
                            Six verified capabilities powering natural real-time dialogue between signing and hearing participants.
                        </p>
                    </div>

                    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                        <!-- Feature 1 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">stream</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Continuous Recognition</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                Recognizes sequences of supported ISL gestures over time rather than requiring static single-frame poses.
                            </p>
                        </div>

                        <!-- Feature 2 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">ballot</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Candidate Suggestions</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                When the model is uncertain, AFONO presents top candidates so the user can choose the correct gesture.
                            </p>
                        </div>

                        <!-- Feature 3 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">mic</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Speech-to-Text</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                Hearing users can respond using speech input, which is automatically transcribed for the signer.
                            </p>
                        </div>

                        <!-- Feature 4 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">keyboard</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Text Input</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                Hearing users can also type a message directly using an intuitive in-app message console.
                            </p>
                        </div>

                        <!-- Feature 5 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">volume_up</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Text-to-Speech</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                Recognized messages can be spoken aloud so hearing conversational partners can listen immediately.
                            </p>
                        </div>

                        <!-- Feature 6 -->
                        <div class="p-7 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col space-y-3.5 feature-card">
                            <div class="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
                                <span class="material-symbols-outlined text-[22px]">speed</span>
                            </div>
                            <h3 class="text-lg font-bold text-on-surface">Real-Time Processing</h3>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                The current prototype runs at approximately 26–28 FPS in the tested environment without noticeable lag.
                            </p>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 5. CANDIDATE SELECTION & AMBIGUITY HANDLING SIMULATION -->
            <section class="w-full py-20 px-6 lg:px-12 max-w-7xl mx-auto" id="comparison">
                <div class="flex flex-col space-y-10">
                    <div class="max-w-3xl space-y-3">
                        <span class="px-3 py-1 rounded-full bg-secondary-fixed text-primary text-xs uppercase font-semibold tracking-wider">CONFIDENCE &amp; AMBIGUITY HANDLING</span>
                        <h2 class="font-display text-3xl sm:text-4xl text-on-surface font-normal">Confidence-aware candidate selection</h2>
                        <p class="text-base text-on-surface-variant leading-relaxed">
                            Instead of guessing when predictions are ambiguous, AFONO empowers the user to select the correct candidate.
                        </p>
                    </div>

                    <!-- Comparison Deck -->
                    <div class="grid grid-cols-1 lg:grid-cols-2 gap-8 items-stretch">
                        <!-- Left: Ambiguous State -->
                        <div class="p-8 rounded-2xl bg-surface-container-high/60 border border-outline-variant/30 flex flex-col justify-between space-y-6">
                            <div class="space-y-4">
                                <div class="flex items-center justify-between">
                                    <span class="text-xs uppercase tracking-wider text-on-surface-variant font-bold">Ambiguous Prediction State</span>
                                    <span class="px-2.5 py-1 rounded-full bg-surface-container-highest text-on-surface-variant text-xs font-semibold">Not completely sure</span>
                                </div>

                                <!-- Probabilities breakdown -->
                                <div class="p-4 rounded-xl bg-surface-container space-y-3">
                                    <p class="text-xs text-on-surface-variant font-semibold">Model Class Probabilities</p>
                                    <div class="space-y-2.5">
                                        <div>
                                            <div class="flex justify-between text-xs font-mono mb-1">
                                                <span class="font-medium">Money</span>
                                                <span class="font-bold text-primary">51%</span>
                                            </div>
                                            <div class="w-full h-2 rounded-full bg-surface-container-highest overflow-hidden">
                                                <div class="h-full bg-primary" style="width: 51%"></div>
                                            </div>
                                        </div>
                                        <div>
                                            <div class="flex justify-between text-xs font-mono mb-1">
                                                <span class="font-medium">Hello</span>
                                                <span>43%</span>
                                            </div>
                                            <div class="w-full h-2 rounded-full bg-surface-container-highest overflow-hidden">
                                                <div class="h-full bg-outline" style="width: 43%"></div>
                                            </div>
                                        </div>
                                        <div>
                                            <div class="flex justify-between text-xs font-mono mb-1">
                                                <span class="font-medium">Help</span>
                                                <span>3%</span>
                                            </div>
                                            <div class="w-full h-2 rounded-full bg-surface-container-highest overflow-hidden">
                                                <div class="h-full bg-outline/40" style="width: 3%"></div>
                                            </div>
                                        </div>
                                    </div>
                                </div>

                                <div class="p-4 rounded-xl bg-surface-container-lowest border border-outline-variant/30 space-y-1">
                                    <p class="text-xs text-on-surface-variant font-semibold uppercase tracking-wider">Pipeline Status</p>
                                    <p class="text-xs text-on-surface-variant">Prediction confidence below automatic threshold. Manual candidate choice available.</p>
                                </div>
                            </div>

                            <div class="flex items-center gap-2 text-on-surface-variant text-xs">
                                <span class="material-symbols-outlined text-[18px] text-primary">info</span>
                                <span>Prevents inaccurate sign commitments during rapid motion</span>
                            </div>
                        </div>

                        <!-- Right: Interactive Candidate Commitment Interface -->
                        <div class="p-8 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-lg flex flex-col justify-between space-y-6">
                            <div class="space-y-4">
                                <div class="flex items-center justify-between">
                                    <span class="text-xs uppercase tracking-wider text-primary font-bold">Candidate Commitment Interface</span>
                                    <span class="px-2.5 py-1 rounded-full bg-secondary-fixed text-primary text-xs font-semibold">User-Selectable Commitment</span>
                                </div>
                                <p class="text-sm text-on-surface-variant">
                                    Choose a candidate instead of letting the system guess:
                                </p>

                                <!-- Interactive Buttons -->
                                <div class="p-4 rounded-xl bg-surface-container-low border border-outline-variant/30 space-y-2.5">
                                    <p class="text-xs text-on-surface-variant font-semibold">Select Intended Sign:</p>
                                    <div class="flex flex-wrap gap-2.5" id="demo-cand-btn-group">
                                        <button type="button" onclick="selectDemoCand('Money', 51)" id="btn-demo-Money" class="px-4 py-2 rounded-lg bg-primary text-on-primary text-xs font-semibold flex items-center gap-1.5 shadow-sm transition-all">
                                            <span class="material-symbols-outlined text-[16px]">check</span>
                                            <span>Money (51%) — Selected</span>
                                        </button>
                                        <button type="button" onclick="selectDemoCand('Hello', 43)" id="btn-demo-Hello" class="px-4 py-2 rounded-lg bg-surface-container-lowest hover:bg-surface-container text-on-surface border border-outline-variant/40 text-xs font-semibold transition-colors">
                                            <span>Hello (43%)</span>
                                        </button>
                                        <button type="button" onclick="selectDemoCand('Help', 3)" id="btn-demo-Help" class="px-4 py-2 rounded-lg bg-surface-container-lowest hover:bg-surface-container text-on-surface border border-outline-variant/40 text-xs font-semibold transition-colors">
                                            <span>Help (3%)</span>
                                        </button>
                                    </div>
                                </div>

                                <!-- Output Result Display -->
                                <div class="p-5 rounded-xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm space-y-2">
                                    <p class="text-xs text-primary font-semibold uppercase tracking-wider">Output Result</p>
                                    <p class="text-base font-bold text-on-surface" id="demo-output-title">
                                        Committed sign: 'Money' → Added to message sequence.
                                    </p>
                                    <p class="text-xs text-on-surface-variant" id="demo-output-desc">
                                        Sign sequence confirmed and ready for speech synthesis.
                                    </p>
                                </div>
                            </div>

                            <div class="flex items-center gap-2 text-primary text-xs font-semibold">
                                <span class="material-symbols-outlined text-[18px]">check_circle</span>
                                <span>Empowers signer control over conversational accuracy</span>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 6. EMPIRICAL VALIDATION & BENCHMARKS (RESEARCH) -->
            <section class="w-full bg-surface-container py-20 px-6 lg:px-12 border-t border-surface-container-high/60" id="research">
                <div class="max-w-7xl mx-auto flex flex-col space-y-16">
                    <div class="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
                        <div class="lg:col-span-5 space-y-5">
                            <span class="px-3 py-1 rounded-full bg-surface-container-highest text-primary text-xs uppercase font-semibold tracking-wider">
                                Prototype Benchmarks
                            </span>
                            <h2 class="font-display text-3xl sm:text-4xl text-on-surface font-normal">
                                Empirical validation &amp; prototype benchmarks.
                            </h2>
                            <p class="text-sm text-on-surface-variant leading-relaxed">
                                The current prototype uses a controlled 11-class vocabulary to validate the complete real-time recognition and communication pipeline. Expanding the vocabulary, increasing signer diversity, and developing sentence-level translation are planned future stages.
                            </p>
                        </div>

                        <!-- Metrics Bento (Verified V3 Statistics) -->
                        <div class="lg:col-span-7 grid grid-cols-2 gap-4">
                            <!-- Metric 1 -->
                            <div class="p-6 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col justify-between space-y-4 feature-card">
                                <span class="material-symbols-outlined text-primary text-[26px]">insights</span>
                                <div>
                                    <p class="font-display text-4xl lg:text-5xl text-on-surface font-light tracking-tight">97.73%</p>
                                    <p class="text-sm text-on-surface font-semibold mt-1">Held-out V3 Accuracy</p>
                                    <p class="text-xs text-on-surface-variant mt-1">43/44 correct held-out test samples; 98.18% macro precision.</p>
                                </div>
                            </div>

                            <!-- Metric 2 -->
                            <div class="p-6 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col justify-between space-y-4 feature-card">
                                <span class="material-symbols-outlined text-primary text-[26px]">category</span>
                                <div>
                                    <p class="font-display text-4xl lg:text-5xl text-on-surface font-light tracking-tight">11</p>
                                    <p class="text-sm text-on-surface font-semibold mt-1">Current ISL Classes</p>
                                    <p class="text-xs text-on-surface-variant mt-1">Accident, Allergy, Doctor, Hello, Help, Love, Money, Pain, Police, Thank_you, Wait.</p>
                                </div>
                            </div>

                            <!-- Metric 3 -->
                            <div class="p-6 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col justify-between space-y-4 feature-card">
                                <span class="material-symbols-outlined text-primary text-[26px]">speed</span>
                                <div>
                                    <p class="font-display text-4xl lg:text-5xl text-on-surface font-light tracking-tight">26–28 FPS</p>
                                    <p class="text-sm text-on-surface font-semibold mt-1">Real-Time Inference</p>
                                    <p class="text-xs text-on-surface-variant mt-1">Measured on standard laptop webcam environment.</p>
                                </div>
                            </div>

                            <!-- Metric 4 -->
                            <div class="p-6 rounded-2xl bg-surface-container-lowest border border-outline-variant/30 shadow-sm flex flex-col justify-between space-y-4 feature-card">
                                <span class="material-symbols-outlined text-primary text-[26px]">verified_user</span>
                                <div>
                                    <p class="font-display text-4xl lg:text-5xl text-on-surface font-light tracking-tight">82/82</p>
                                    <p class="text-sm text-on-surface font-semibold mt-1">Automated Tests Passed</p>
                                    <p class="text-xs text-on-surface-variant mt-1">Full test suite validating temporal pipeline &amp; landmark normalization.</p>
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Academic Attribution Card -->
                    <div class="p-8 md:p-10 rounded-2xl bg-surface-container-lowest border border-outline-variant/40 shadow-sm flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
                        <div class="space-y-2">
                            <span class="px-2.5 py-1 rounded-full bg-secondary-fixed text-primary text-xs font-semibold tracking-wider uppercase">ACADEMIC ORIGIN</span>
                            <h3 class="font-display text-2xl text-on-surface font-medium">Built as an MCA Capstone Research Prototype</h3>
                            <p class="text-sm text-on-surface-variant max-w-2xl leading-relaxed">
                                Developed at PES University to explore robust continuous Indian Sign Language recognition for real-time communication.
                            </p>
                        </div>
                        <div class="inline-flex items-center gap-2 p-3 rounded-xl bg-surface-container-low text-xs text-primary font-semibold border border-outline-variant/30">
                            <span class="material-symbols-outlined text-[18px]">school</span>
                            <span>Controlled Vocabulary • Real-Time Landmark Inference • Two-Way Local Interface</span>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 7. FUTURE SCOPE & ROADMAP -->
            <section class="w-full py-20 px-6 lg:px-12 max-w-7xl mx-auto" id="roadmap">
                <div class="flex flex-col space-y-12">
                    <div class="text-center max-w-2xl mx-auto space-y-3">
                        <span class="px-3 py-1 rounded-full bg-secondary-fixed text-primary text-xs uppercase font-semibold tracking-wider">ROADMAP</span>
                        <h2 class="font-display text-3xl sm:text-4xl text-on-surface font-normal">Where AFONO goes next</h2>
                        <p class="text-base text-on-surface-variant">Planned research and engineering stages beyond the current 11-class prototype:</p>
                    </div>

                    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                        <!-- Scope 1 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Larger ISL vocabulary</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Expanding beyond emergency and basic conversational signs.</p>
                        </div>

                        <!-- Scope 2 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">A–Z fingerspelling</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Alphabet fingerspelling recognition for proper nouns and names.</p>
                        </div>

                        <!-- Scope 3 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Larger multi-signer dataset</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Incorporating more varied signing tempos and body anatomies.</p>
                        </div>

                        <!-- Scope 4 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">More robust environmental testing</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Validating across variable lighting conditions and backgrounds.</p>
                        </div>

                        <!-- Scope 5 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Sentence-level translation</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">ISL-to-English grammar translation with syntax restructuring.</p>
                        </div>

                        <!-- Scope 6 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Transformer temporal models</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Evaluating attention architectures for longer temporal horizons.</p>
                        </div>

                        <!-- Scope 7 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">RGB + pose multimodal fusion</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Fusing appearance cues with landmark skeletal coordinate graphs.</p>
                        </div>

                        <!-- Scope 8 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Remote WebRTC communication</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Peer-to-peer video calling with integrated real-time recognition overlay.</p>
                        </div>

                        <!-- Scope 9 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Improved sign visualization</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">Enhanced visual feedback tokens and avatar-assisted rendering.</p>
                        </div>

                        <!-- Scope 10 -->
                        <div class="p-5 rounded-xl bg-surface-container-low border border-outline-variant/30 flex flex-col space-y-2 feature-card">
                            <span class="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-surface-container text-primary w-fit">Future</span>
                            <p class="text-sm font-bold text-on-surface">Mobile deployment</p>
                            <p class="text-xs text-on-surface-variant leading-relaxed">On-device quantization for iOS and Android smartphones.</p>
                        </div>
                    </div>
                </div>
            </section>

            <!-- 8. FINAL CALL TO ACTION (TRY PROTOTYPE DEMO) -->
            <section class="w-full py-20 px-6 lg:px-12 max-w-7xl mx-auto" id="cta">
                <div class="relative rounded-3xl bg-surface-container-lowest p-10 md:p-16 border border-outline-variant/40 shadow-xl overflow-hidden text-center flex flex-col items-center space-y-8">
                    <!-- Ambient circles -->
                    <div class="absolute -top-24 -left-24 w-72 h-72 rounded-full bg-secondary-fixed/50 blur-3xl pointer-events-none"></div>
                    <div class="absolute -bottom-24 -right-24 w-72 h-72 rounded-full bg-primary/5 blur-3xl pointer-events-none"></div>

                    <div class="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-surface-container text-xs text-primary font-semibold">
                        <span class="material-symbols-outlined text-[16px]">science</span>
                        <span>Working Research Prototype</span>
                    </div>

                    <h2 class="font-display text-3xl sm:text-4xl md:text-5xl text-on-surface max-w-2xl font-normal leading-tight">
                        Experience the <br class="hidden sm:inline"/>
                        <span class="italic text-primary font-normal">working prototype.</span>
                    </h2>

                    <p class="text-base text-on-surface-variant max-w-xl leading-relaxed">
                        Test the 11-class real-time recognition model, speech synthesis, and local two-way interface.
                    </p>

                    <!-- Action Buttons -->
                    <div class="w-full max-w-md flex flex-col sm:flex-row items-center justify-center gap-3.5 pt-2">
                        <a class="w-full sm:w-auto px-7 py-3.5 rounded-lg bg-primary text-on-primary text-sm font-semibold shadow-md hover:bg-secondary transition-all" href="/app">
                            Try Prototype Demo
                        </a>
                        <a class="w-full sm:w-auto px-6 py-3.5 rounded-lg bg-surface-container-lowest text-on-surface text-sm font-semibold border border-outline-variant/50 hover:bg-surface-container transition-all" href="#research">
                            View Research Details
                        </a>
                    </div>

                    <!-- Reassurance badges -->
                    <div class="flex flex-wrap items-center justify-center gap-4 text-on-surface-variant text-xs pt-2">
                        <div class="flex items-center gap-1.5">
                            <span class="material-symbols-outlined text-primary text-[16px]">check</span>
                            <span>Tested in Chrome, Safari &amp; Edge</span>
                        </div>
                        <span class="opacity-30">•</span>
                        <div class="flex items-center gap-1.5">
                            <span class="material-symbols-outlined text-primary text-[16px]">check</span>
                            <span>No specialized hardware required</span>
                        </div>
                    </div>
                </div>
            </section>

        </div>
    </main>

    <!-- Global Footer -->
    <footer class="w-full bg-surface-container-low text-on-surface-variant pt-12 pb-8 border-t border-surface-container-high/60">
        <div class="max-w-7xl mx-auto px-6 lg:px-12">
            <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-8 pb-10 border-b border-outline-variant/30">
                <!-- Col 1 & 2 -->
                <div class="lg:col-span-2 flex flex-col pr-0 lg:pr-6 space-y-3">
                    <div class="flex items-center gap-2">
                        <span class="font-display text-2xl font-bold text-on-surface">AFONO</span>
                        <span class="px-2.5 py-0.5 rounded-full bg-surface-container-high text-primary text-xs font-semibold">ISL Prototype</span>
                    </div>
                    <p class="text-sm text-on-surface-variant leading-relaxed max-w-sm">
                        AFONO — Real-time Indian Sign Language recognition prototype connecting signing and hearing users through speech and text.
                    </p>
                    <div class="flex items-center gap-2 text-xs text-on-surface-variant bg-surface-container p-2.5 rounded-lg border border-outline-variant/20">
                        <span class="material-symbols-outlined text-[16px] text-primary">school</span>
                        <span>PES University • MCA Capstone Research</span>
                    </div>
                </div>

                <!-- Col 3: Navigation -->
                <div class="flex flex-col space-y-2">
                    <p class="text-xs font-bold text-on-surface uppercase tracking-wider mb-1">Navigation</p>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="#pipeline">How It Works</a>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="#features">Features</a>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="/app">Experience Demo</a>
                </div>

                <!-- Col 4: Research -->
                <div class="flex flex-col space-y-2">
                    <p class="text-xs font-bold text-on-surface uppercase tracking-wider mb-1">Research</p>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="#research">Research &amp; Metrics</a>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="#roadmap">Future Scope</a>
                    <a class="text-sm text-on-surface-variant hover:text-primary transition-colors py-0.5" href="/app">Try AFONO</a>
                </div>

                <!-- Col 5: Specs -->
                <div class="flex flex-col space-y-2">
                    <p class="text-xs font-bold text-on-surface uppercase tracking-wider mb-1">Prototype Specs</p>
                    <span class="text-sm text-on-surface-variant py-0.5">11 ISL Classes</span>
                    <span class="text-sm text-on-surface-variant py-0.5">MediaPipe + V3 LSTM</span>
                    <span class="text-sm text-on-surface-variant py-0.5">26–28 FPS Local Inference</span>
                </div>
            </div>

            <!-- Bottom Copyright Line -->
            <div class="pt-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-on-surface-variant">
                <span>© AFONO Prototype • MCA Capstone Research at PES University</span>
                <div class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface-container text-on-surface font-medium">
                    <span class="material-symbols-outlined text-[15px] text-primary">analytics</span>
                    <span>11-Class Continuous Recognition</span>
                </div>
            </div>
        </div>
    </footer>

    <!-- Interactive Candidate Selection Demo Script -->
    <script>
        function selectDemoCand(label, pct) {
            const btnGroup = document.getElementById('demo-cand-btn-group');
            const buttons = btnGroup.getElementsByTagName('button');
            
            for (let btn of buttons) {
                btn.className = "px-4 py-2 rounded-lg bg-surface-container-lowest hover:bg-surface-container text-on-surface border border-outline-variant/40 text-xs font-semibold transition-colors";
                btn.innerHTML = `<span>${btn.id.replace('btn-demo-', '')} (${btn.id === 'btn-demo-Money' ? '51%' : (btn.id === 'btn-demo-Hello' ? '43%' : '3%')})</span>`;
            }

            const activeBtn = document.getElementById(`btn-demo-${label}`);
            if (activeBtn) {
                activeBtn.className = "px-4 py-2 rounded-lg bg-primary text-on-primary text-xs font-semibold flex items-center gap-1.5 shadow-sm transition-all";
                activeBtn.innerHTML = `<span class="material-symbols-outlined text-[16px]">check</span><span>${label} (${pct}%) — Selected</span>`;
            }

            document.getElementById('demo-output-title').textContent = `Committed sign: '${label}' → Added to message sequence.`;
            document.getElementById('demo-output-desc').textContent = `Sign '${label}' confirmed with ${pct}% user choice. Ready for continuous sequence or speech.`;
        }
    </script>
</body>
</html>
"""
