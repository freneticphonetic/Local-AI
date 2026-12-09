/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.ui.common.tts

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.platform.LocalContext
import java.util.Locale
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

private const val TAG = "AGTextToSpeechHelper"

/**
 * Lifecycle-aware helper wrapping Android's native TextToSpeech engine.
 * Leverages the device's installed natural voices (such as Google Speech Services on Pixel).
 * Completely offline with zero network permissions.
 */
class TextToSpeechHelper(context: Context) : TextToSpeech.OnInitListener {
  private val appContext = context.applicationContext
  private var tts: TextToSpeech? = TextToSpeech(appContext, this)
  private val _currentlySpeakingId = MutableStateFlow<String?>(null)
  val currentlySpeakingId: StateFlow<String?> = _currentlySpeakingId.asStateFlow()

  @Volatile
  private var isInitialized = false

  override fun onInit(status: Int) {
    if (status == TextToSpeech.SUCCESS) {
      isInitialized = true
      try {
        val defaultLocale = Locale.getDefault()
        tts?.language = defaultLocale
      } catch (e: Exception) {
        Log.w(TAG, "Error setting TTS language: ${e.message}")
      }
      tts?.setOnUtteranceProgressListener(
        object : UtteranceProgressListener() {
          override fun onStart(utteranceId: String?) {
            _currentlySpeakingId.value = utteranceId
          }

          override fun onDone(utteranceId: String?) {
            if (_currentlySpeakingId.value == utteranceId) {
              _currentlySpeakingId.value = null
            }
          }

          @Deprecated("Deprecated in Java")
          override fun onError(utteranceId: String?) {
            if (_currentlySpeakingId.value == utteranceId) {
              _currentlySpeakingId.value = null
            }
          }
        }
      )
    } else {
      Log.e(TAG, "Failed to initialize Android TextToSpeech, status: $status")
    }
  }

  fun toggle(id: String, rawText: String) {
    if (_currentlySpeakingId.value == id) {
      stop()
      return
    }
    stop()
    val cleanText = sanitizeMarkdownForSpeech(rawText)
    if (cleanText.isBlank()) return
    _currentlySpeakingId.value = id
    tts?.speak(cleanText, TextToSpeech.QUEUE_FLUSH, null, id)
  }

  fun stop() {
    try {
      tts?.stop()
    } catch (e: Exception) {
      Log.w(TAG, "Error stopping TTS: ${e.message}")
    }
    _currentlySpeakingId.value = null
  }

  fun shutdown() {
    stop()
    try {
      tts?.shutdown()
    } catch (e: Exception) {
      Log.w(TAG, "Error shutting down TTS: ${e.message}")
    }
    tts = null
    isInitialized = false
  }

  companion object {
    /**
     * Sanitizes markdown formatted AI responses into clean, natural speech text.
     */
    fun sanitizeMarkdownForSpeech(markdown: String): String {
      return markdown
        // Replace code fences ```...``` with "code block"
        .replace(Regex("```[\\s\\S]*?```"), " code block ")
        // Replace inline code `code` with code
        .replace(Regex("`([^`]+)`"), "$1")
        // Replace markdown links [text](url) with text
        .replace(Regex("\\[([^\\]]+)\\]\\([^)]+\\)"), "$1")
        // Remove markdown headings #, ##, etc.
        .replace(Regex("(?m)^#{1,6}\\s+"), "")
        // Remove bold/italics markers (*, _, ~)
        .replace(Regex("[*_~]{1,3}"), "")
        // Remove blockquote markers
        .replace(Regex("(?m)^>\\s*"), "")
        // Remove bullet list markers
        .replace(Regex("(?m)^\\s*[-*+]\\s+"), "")
        // Remove numbered lists
        .replace(Regex("(?m)^\\s*\\d+\\.\\s+"), "")
        // Collapse whitespace
        .replace(Regex("\\s+"), " ")
        .trim()
    }
  }
}

@Composable
fun rememberTextToSpeechHelper(): TextToSpeechHelper {
  val context = LocalContext.current
  val helper = remember(context) { TextToSpeechHelper(context) }
  DisposableEffect(helper) {
    onDispose {
      helper.shutdown()
    }
  }
  return helper
}
