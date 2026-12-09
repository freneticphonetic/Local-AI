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

package com.google.ai.edge.gallery.runtime

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ToolProvider
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.Content
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.GenerativeModel
import com.google.mlkit.genai.prompt.SystemInstruction
import java.util.concurrent.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

private const val TAG = "AGAiCoreModelHelper"

data class AiCoreModelInstance(
  val client: GenerativeModel,
  var systemInstructionText: String? = null,
  val historyContents: MutableList<Content> = mutableListOf(),
  var currentJob: Job? = null,
)

/**
 * On-device runtime helper using Android system AICore and ML Kit GenAI Prompt API
 * to access Gemini Nano locally without internet connectivity.
 */
object AiCoreModelHelper : LlmModelHelper {

  override fun initialize(
    context: Context,
    model: Model,
    taskId: String,
    supportImage: Boolean,
    supportAudio: Boolean,
    onDone: (String) -> Unit,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    coroutineScope: CoroutineScope?,
  ) {
    val scope = coroutineScope ?: CoroutineScope(Dispatchers.IO)
    scope.launch(Dispatchers.IO) {
      try {
        val client = Generation.getClient()
        val status = client.checkStatus()
        if (status == FeatureStatus.AVAILABLE) {
          try {
            client.warmup()
          } catch (e: Exception) {
            Log.w(TAG, "AICore warmup notice: ${e.message}")
          }
          val systemText = systemInstruction?.toString()?.takeIf { it.isNotBlank() }
          model.instance =
            AiCoreModelInstance(
              client = client,
              systemInstructionText = systemText,
            )
          onDone("")
        } else {
          client.close()
          val errorMsg =
            when (status) {
              FeatureStatus.DOWNLOADABLE ->
                "Gemini Nano is downloadable in device Settings > System > AICore."
              FeatureStatus.DOWNLOADING ->
                "Gemini Nano is currently downloading on device."
              else ->
                "Gemini Nano is not available on this device."
            }
          onDone(errorMsg)
        }
      } catch (e: Exception) {
        Log.e(TAG, "AICore initialization failed", e)
        onDone("Gemini Nano initialization failed: ${e.message ?: "Unknown error"}")
      }
    }
  }

  override fun resetConversation(
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    enableConversationConstrainedDecoding: Boolean,
    initialMessages: List<Message>,
  ) {
    val instance = model.instance as? AiCoreModelInstance ?: return
    instance.currentJob?.cancel()
    instance.currentJob = null
    instance.systemInstructionText = systemInstruction?.toString()?.takeIf { it.isNotBlank() }
    instance.historyContents.clear()
    for (msg in initialMessages) {
      val text = msg.toString()
      if (text.isNotBlank()) {
        instance.historyContents.add(Content.Builder().text(text).build())
      }
    }
  }

  override fun cleanUp(model: Model, onDone: () -> Unit) {
    val instance = model.instance as? AiCoreModelInstance
    if (instance != null) {
      instance.currentJob?.cancel()
      instance.currentJob = null
      instance.historyContents.clear()
      try {
        instance.client.close()
      } catch (e: Exception) {
        Log.e(TAG, "Failed to close AICore client", e)
      }
      model.instance = null
    }
    onDone()
  }

  override fun stopResponse(model: Model) {
    val instance = model.instance as? AiCoreModelInstance ?: return
    instance.currentJob?.cancel()
    instance.currentJob = null
  }

  override fun runInference(
    model: Model,
    input: String,
    resultListener: ResultListener,
    cleanUpListener: CleanUpListener,
    onError: (message: String) -> Unit,
    images: List<Bitmap>,
    audioClips: List<ByteArray>,
    coroutineScope: CoroutineScope?,
    extraContext: Map<String, String>?,
  ) {
    val instance = model.instance as? AiCoreModelInstance
    if (instance == null) {
      onError("AiCore model instance is not initialized.")
      return
    }

    val scope = coroutineScope ?: CoroutineScope(Dispatchers.IO)
    instance.currentJob?.cancel()

    val newContentBuilder = Content.Builder()
    if (images.isNotEmpty()) {
      newContentBuilder.image(images.first())
    }
    if (input.trim().isNotEmpty()) {
      newContentBuilder.text(input)
    }
    val userContent = newContentBuilder.build()
    instance.historyContents.add(userContent)

    val builder = GenerateContentRequest.Builder(instance.historyContents)
    val systemInstructionText = instance.systemInstructionText
    if (!systemInstructionText.isNullOrBlank()) {
      builder.systemInstruction = SystemInstruction(systemInstructionText)
    }
    val topK = model.getIntConfigValue(ConfigKeys.TOPK, defaultValue = 40)
    val temperature = model.getFloatConfigValue(ConfigKeys.TEMPERATURE, defaultValue = 0.7f)
    val maxOutputTokens =
      model.getIntConfigValue(ConfigKeys.MAX_OUTPUT_TOKENS, defaultValue = 1024)

    builder.topK = topK
    builder.temperature = temperature.coerceIn(0.0f, 1.0f)
    builder.maxOutputTokens = maxOutputTokens

    val request = builder.build()

    instance.currentJob =
      scope.launch(Dispatchers.IO) {
        val fullResponseBuilder = StringBuilder()
        try {
          instance.client.generateContentStream(request).collect { response ->
            val candidate = response.candidates.firstOrNull()
            val chunk = candidate?.text ?: ""
            val thought = response.thoughtProcess.firstOrNull()?.text
            if (chunk.isNotEmpty() || thought != null) {
              fullResponseBuilder.append(chunk)
              resultListener(chunk, false, thought)
            }
          }
          val fullResponse = fullResponseBuilder.toString()
          if (fullResponse.isNotEmpty()) {
            instance.historyContents.add(Content.Builder().text(fullResponse).build())
          }
          resultListener("", true, null)
        } catch (e: CancellationException) {
          Log.i(TAG, "AICore inference cancelled")
          val partial = fullResponseBuilder.toString()
          if (partial.isNotEmpty()) {
            instance.historyContents.add(Content.Builder().text(partial).build())
          }
          resultListener("", true, null)
        } catch (e: Exception) {
          Log.e(TAG, "AICore inference error", e)
          cleanUpListener()
          onError(e.message ?: "AICore inference error")
        } finally {
          instance.currentJob = null
        }
      }
  }
}
