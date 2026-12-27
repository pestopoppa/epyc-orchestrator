plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.epyc.ufh"
    compileSdk = 34
    defaultConfig {
        applicationId = "org.epyc.ufh.intranet"
        minSdk = 26
        targetSdk = 34
        versionCode = 10
        versionName = "0.3.0"
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    composeOptions { kotlinCompilerExtensionVersion = "1.5.14" }
    sourceSets["main"].java.srcDirs("src/main/kotlin")
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303") // JVM implementation for Android JSON APIs

    implementation(platform("androidx.compose:compose-bom:2024.06.00")) // Apache-2.0
    implementation("androidx.compose.ui:ui") // Apache-2.0
    implementation("androidx.compose.material3:material3") // Apache-2.0
    implementation("androidx.compose.material:material-icons-extended") // Apache-2.0
    implementation("androidx.activity:activity-compose:1.9.0") // Apache-2.0
    implementation("androidx.security:security-crypto:1.1.0-alpha06") // Apache-2.0
    implementation("com.squareup.okhttp3:okhttp:4.12.0") // Apache-2.0
    implementation("com.squareup.okhttp3:okhttp-sse:4.12.0") // Apache-2.0
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1") // Apache-2.0
}
