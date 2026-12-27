plugins { id("com.android.application") }
val liteRtNative by configurations.creating
val extractLiteRtNative by tasks.registering(Sync::class) {
    from({ liteRtNative.map { zipTree(it) } }) { include("jni/arm64-v8a/libLiteRt.so") }
    into(layout.buildDirectory.dir("litert-native"))
}
val nativeNotices by tasks.registering(Sync::class) {
    from("src/main/cpp/third_party") { include("*/LICENSE", "*/NOTICE") }
    into(layout.buildDirectory.dir("generated/native-notices/third_party"))
}
android {
    namespace = "com.fydnn.dimensity"
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "28.2.13676358"
    defaultConfig {
        applicationId = "com.fydnn.dimensity"
        minSdk = 31
        targetSdk = 36
        versionCode = 14
        versionName = "0.8.0"
        testInstrumentationRunner = "com.fydnn.dimensity.NpuDeviceInstrumentation"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild { cmake { arguments += "-DLITERT_AAR_DIR=${layout.buildDirectory.dir("litert-native").get().asFile.invariantSeparatorsPath}" } }
    }
    buildTypes {
        debug {
            isDebuggable = true
        }
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    lint {
        abortOnError = true
        warningsAsErrors = false
    }
    testOptions {
        unitTests.all {
            it.testLogging {
                showStandardStreams = true
            }
        }
    }
    packaging { jniLibs.useLegacyPackaging = true }
    sourceSets.getByName("main").assets.srcDir(layout.buildDirectory.dir("generated/native-notices"))
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }
}
tasks.named("preBuild") { dependsOn(nativeNotices) }
tasks.configureEach {
    if (name.startsWith("configureCMake") || name.startsWith("buildCMake")) dependsOn(extractLiteRtNative)
}
dependencies {
    liteRtNative("com.google.ai.edge.litert:litert:2.3.0@aar")
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.3.0")
    implementation("org.jetbrains.kotlin:kotlin-stdlib:2.1.20")
    testImplementation("junit:junit:4.13.2")
}
