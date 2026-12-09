use serde_json::{Value, json};

use super::*;

fn req(v: Value) -> types::completions::Request {
	serde_json::from_value(v).expect("valid completions request")
}

fn to_gemini(v: Value) -> Value {
	let bytes = from_completions::translate(&req(v)).expect("translate ok");
	serde_json::from_slice(&bytes).expect("valid json")
}

fn msg_req(v: Value) -> types::messages::Request {
	serde_json::from_value(v).expect("valid messages request")
}

fn to_gemini_msg(v: Value) -> Value {
	let bytes = from_messages::translate(&msg_req(v), None).expect("translate ok");
	serde_json::from_slice(&bytes).expect("valid json")
}

fn gemini_response_bytes(v: Value) -> bytes::Bytes {
	bytes::Bytes::from(serde_json::to_vec(&v).expect("serialize gemini response"))
}

/// Run a Gemini response through the real `translate_response` entry and return the
/// client-facing JSON (after the untyped completions::Response round-trip + serialize),
/// so tests assert what a client actually receives, not the pre-deserialize intermediate.
fn resp(v: Value) -> Value {
	let out =
		to_completions::translate_response(&gemini_response_bytes(v)).expect("translate_response ok");
	let serialized = out.serialize().expect("serialize completions response");
	serde_json::from_slice(&serialized).expect("valid json")
}

/// Run a Gemini response through `translate_response` and return the `LLMResponse` used to
/// populate CEL/log fields.
fn llm_resp(v: Value) -> crate::LLMResponse {
	to_completions::translate_response(&gemini_response_bytes(v))
		.expect("translate_response ok")
		.to_llm_response(crate::LogContentFields::default())
}

// ---------- Request: roles, system, content ----------

#[test]
fn consecutive_same_role_messages_merge() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [
			{ "role": "user", "content": "a" },
			{ "role": "user", "content": "b" },
			{ "role": "assistant", "content": "c" }
		]
	}));
	// Two entries, not three: [user(a,b), model(c)]
	assert_eq!(g["contents"].as_array().unwrap().len(), 2);
	assert_eq!(g["contents"][0]["role"], "user");
	assert_eq!(g["contents"][0]["parts"].as_array().unwrap().len(), 2);
	assert_eq!(g["contents"][1]["role"], "model");
}

/// Claude Code sends a `role: system` message after the first user turn and another one on every
/// later turn. Vertex's implicit cache matches on the request prefix, so each turn's request must
/// start with the previous turn's request: systemInstruction unchanged, earlier contents untouched.
#[test]
fn mid_conversation_system_messages_keep_the_prefix_stable() {
	let turn = |n: usize| {
		let mut messages = vec![
			json!({ "role": "user", "content": "read the files" }),
			json!({ "role": "system", "content": "# Environment" }),
		];
		for i in 0..n {
			messages.push(json!({ "role": "assistant", "content": [
				{ "type": "tool_use", "id": format!("call_{i}"), "name": "Read", "input": { "i": i } }
			]}));
			messages.push(json!({ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": format!("call_{i}"), "content": format!("file {i}") }
			]}));
			messages
				.push(json!({ "role": "system", "content": format!("<total_tokens>{i}</total_tokens>") }));
		}
		to_gemini_msg(json!({
			"model": "gemini-3.8-flash",
			"max_tokens": 1024,
			"system": "You are Claude Code.",
			"tools": [{ "name": "Read", "input_schema": { "type": "object" } }],
			"messages": messages
		}))
	};
	let (prev, next) = (turn(2), turn(3));
	assert_eq!(prev["systemInstruction"], next["systemInstruction"]);
	assert_eq!(
		next["systemInstruction"]["parts"][0]["text"],
		"You are Claude Code."
	);
	let (prev, next) = (
		prev["contents"].as_array().unwrap(),
		next["contents"].as_array().unwrap(),
	);
	assert!(next.len() > prev.len());
	assert_eq!(prev[..], next[..prev.len()]);
	// The mid-conversation system text stays where it was sent.
	assert_eq!(prev[0]["parts"][1]["text"], "# Environment");
	assert_eq!(
		prev.last().unwrap()["parts"][0]["text"],
		"<total_tokens>1</total_tokens>"
	);
}

/// System messages ahead of the first turn are still instructions, not conversation.
#[test]
fn leading_system_messages_go_to_system_instruction() {
	let g = to_gemini_msg(json!({
		"model": "gemini-3.8-flash",
		"max_tokens": 1024,
		"system": "a",
		"messages": [
			{ "role": "system", "content": "b" },
			{ "role": "user", "content": "hi" }
		]
	}));
	assert_eq!(g["systemInstruction"]["parts"][0]["text"], "a\nb");
	assert_eq!(g["contents"].as_array().unwrap().len(), 1);
}

#[test]
fn empty_messages_get_synthetic_user_entry() {
	let g = to_gemini(json!({ "model": "gemini-2.5-flash", "messages": [] }));
	assert_eq!(g["contents"][0]["role"], "user");
	assert_eq!(g["contents"][0]["parts"][0]["text"], " ");
}

// ---------- Request: content parts / images ----------

#[test]
fn gs_url_without_extension_or_hint_is_rejected() {
	let err = from_completions::translate(&req(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": [
			{ "type": "image_url", "image_url": { "url": "gs://bucket/object" } }
		]}]
	})));
	assert!(
		err.is_err(),
		"extension-less gs:// with no MIME hint must be rejected before egress"
	);
}

#[test]
fn gs_url_uses_explicit_mime_hint() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": [
			{ "type": "image_url",
				"image_url": { "url": "gs://bucket/object", "format": "image/webp" } }
		]}]
	}));
	assert_eq!(
		g["contents"][0]["parts"][0]["fileData"]["mimeType"],
		"image/webp"
	);
}

// ---------- Request: content parts / files ----------

fn file_content(file: Value) -> Value {
	json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": [
			{ "type": "text", "text": "What is this document about?" },
			{ "type": "file", "file": file }
		]}]
	})
}

#[test]
fn file_data_url_becomes_inline_data() {
	let g = to_gemini(file_content(json!({
		"filename": "report.pdf",
		"file_data": "data:application/pdf;base64,JVBERi0xLjQK"
	})));
	let part = &g["contents"][0]["parts"][1];
	assert_eq!(part["inlineData"]["mimeType"], "application/pdf");
	assert_eq!(part["inlineData"]["data"], "JVBERi0xLjQK");
}

#[test]
fn file_gs_uri_takes_mime_from_filename() {
	// The gs:// object has no extension, so the mime can only come from `filename`.
	let g = to_gemini(file_content(json!({
		"filename": "report.pdf",
		"file_data": "gs://bucket/object"
	})));
	let part = &g["contents"][0]["parts"][1];
	assert_eq!(part["fileData"]["fileUri"], "gs://bucket/object");
	assert_eq!(part["fileData"]["mimeType"], "application/pdf");
}

#[test]
fn file_gs_uri_without_extension_or_hint_is_rejected() {
	let err = from_completions::translate(&req(file_content(json!({
		"file_data": "gs://bucket/object"
	}))));
	assert!(
		err.is_err(),
		"extension-less gs:// file with no MIME hint must be rejected before egress"
	);
}

#[test]
fn data_url_without_media_type_falls_back_to_filename() {
	let g = to_gemini(file_content(json!({
		"filename": "report.pdf",
		"file_data": "data:;base64,JVBERi0xLjQK"
	})));
	assert_eq!(
		g["contents"][0]["parts"][1]["inlineData"]["mimeType"],
		"application/pdf"
	);
}

#[test]
fn data_url_without_media_type_or_filename_is_rejected() {
	let err = from_completions::translate(&req(file_content(
		json!({ "file_data": "data:;base64,JVBERi0xLjQK" }),
	)));
	assert!(
		err.is_err(),
		"an empty mimeType is rejected by Vertex, so it must not be sent"
	);
}

#[test]
fn raw_base64_file_data_takes_mime_from_filename() {
	let g = to_gemini(file_content(json!({
		"filename": "report.pdf",
		"file_data": "JVBERi0xLjQK"
	})));
	let part = &g["contents"][0]["parts"][1];
	assert_eq!(part["inlineData"]["mimeType"], "application/pdf");
	assert_eq!(part["inlineData"]["data"], "JVBERi0xLjQK");
}

#[test]
fn raw_base64_file_data_without_a_mime_source_is_rejected() {
	let err = from_completions::translate(&req(file_content(json!({ "file_data": "JVBERi0xLjQK" }))));
	assert!(
		err.is_err(),
		"raw base64 with no filename or hint cannot yield the mimeType Vertex requires"
	);
}

#[test]
fn file_id_holding_a_gs_uri_becomes_file_data() {
	// Some clients put a bucket URI in `file_id` rather than `file_data`; Vertex can fetch
	// that directly, so it is honoured instead of being treated as an opaque OpenAI id.
	let g = to_gemini(file_content(json!({ "file_id": "gs://bucket/report.pdf" })));
	let part = &g["contents"][0]["parts"][1];
	assert_eq!(part["fileData"]["fileUri"], "gs://bucket/report.pdf");
	assert_eq!(part["fileData"]["mimeType"], "application/pdf");
}

#[test]
fn file_id_is_rejected_rather_than_dropped() {
	// Vertex has no OpenAI Files store, so an opaque file_id cannot be resolved. It must
	// error rather than silently vanish from the request (#3117).
	let err = from_completions::translate(&req(file_content(json!({ "file_id": "file-abc123" }))));
	let err = err.expect_err("opaque file_id must be rejected");
	// Load-bearing: classify_ai_request maps UnsupportedConversion to 400, InvalidResponse to 503.
	assert!(
		matches!(err, crate::AIError::UnsupportedConversion(_)),
		"bad client input must be a request error, got {err:?}"
	);
	assert!(
		format!("{err:?}").contains("file_id"),
		"error should name the field: {err:?}"
	);
}

#[test]
fn file_part_without_data_or_id_is_rejected() {
	let err = from_completions::translate(&req(file_content(json!({ "filename": "report.pdf" }))));
	assert!(
		err.is_err(),
		"a file part carrying no payload must be rejected"
	);
}

#[test]
fn rejected_signed_url_omits_query_from_error() {
	let err = from_completions::translate(&req(file_content(json!({
		"file_id": "https://storage.googleapis.com/bucket/object?X-Goog-Signature=secret"
	}))))
	.expect_err("extension-less URL without a MIME hint must be rejected");
	let msg = err.to_string();
	assert!(!msg.contains("secret"), "{msg}");
	assert!(
		msg.contains("https://storage.googleapis.com/bucket/object"),
		"{msg}"
	);
}

#[test]
fn empty_string_user_content_is_preserved() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "" }]
	}));
	// Distinct from the synthetic " " filler: an explicit "" round-trips as {text: ""}.
	assert_eq!(g["contents"][0]["role"], "user");
	assert_eq!(g["contents"][0]["parts"][0]["text"], "");
}

#[test]
fn http_image_url_is_rejected() {
	let err = from_completions::translate(&req(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": [
			{ "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
		]}]
	})));
	assert!(err.is_err(), "http(s) image_url must be rejected");
}

// ---------- Request: tools ----------

#[test]
fn tool_choice_mapping() {
	let auto = to_gemini(json!({
		"model": "gemini-2.5-flash", "messages": [{ "role": "user", "content": "x" }],
		"tool_choice": "auto"
	}));
	assert_eq!(auto["toolConfig"]["functionCallingConfig"]["mode"], "AUTO");

	let none = to_gemini(json!({
		"model": "gemini-2.5-flash", "messages": [{ "role": "user", "content": "x" }],
		"tool_choice": "none"
	}));
	assert_eq!(none["toolConfig"]["functionCallingConfig"]["mode"], "NONE");

	let required = to_gemini(json!({
		"model": "gemini-2.5-flash", "messages": [{ "role": "user", "content": "x" }],
		"tool_choice": "required"
	}));
	assert_eq!(
		required["toolConfig"]["functionCallingConfig"]["mode"],
		"ANY"
	);

	let named = to_gemini(json!({
		"model": "gemini-2.5-flash", "messages": [{ "role": "user", "content": "x" }],
		"tool_choice": { "type": "function", "function": { "name": "f" } }
	}));
	assert_eq!(named["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
	assert_eq!(
		named["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
		"f"
	);
}

#[test]
fn vertex_omits_tool_call_id_on_function_parts() {
	// Vertex generateContent rejects `id` on functionCall/functionResponse (unlike AI Studio):
	// "Invalid JSON payload received. Unknown name \"id\" ... Cannot find field". Encodes the
	// rule so a future blind snapshot accept can't silently reintroduce it.
	let g = to_gemini(json!({
		"model": "gemini-2.5-pro",
		"messages": [
			{ "role": "user", "content": "Weather in Berlin?" },
			{ "role": "assistant", "content": null, "tool_calls": [
				{ "id": "call_1", "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"location\":\"Berlin\"}" } }
			]},
			{ "role": "tool", "tool_call_id": "call_1", "name": "get_weather",
				"content": "{\"temp\":9}" }
		],
		"tools": [{ "type": "function", "function": {
			"name": "get_weather", "description": "Get the current weather in a location",
			"parameters": { "type": "object", "properties": { "location": { "type": "string" } } }
		}}]
	}));

	let fc = &g["contents"][1]["parts"][0]["functionCall"];
	assert_eq!(fc["name"], "get_weather");
	assert!(
		fc.get("id").is_none(),
		"functionCall must not carry `id`: Vertex rejects it"
	);

	let fr = &g["contents"][2]["parts"][0]["functionResponse"];
	assert_eq!(fr["name"], "get_weather");
	assert_eq!(
		g["contents"][2]["parts"].as_array().unwrap().len(),
		1,
		"functionResponse must not have sibling parts"
	);
	assert!(
		fr.get("id").is_none(),
		"functionResponse must not carry `id`: Vertex rejects it"
	);
}

#[test]
fn thought_signature_round_trips_through_tool_call_id() {
	// Gemini 3 thinking models attach a thoughtSignature to functionCall parts and HARD-400 on
	// the next turn if it isn't echoed back ("Function call is missing a thought_signature in
	// functionCall parts"). A non-standard field on the OpenAI tool_call won't survive, since
	// clients drop unknown fields, so the signature is encoded into `tool_call_id` (which clients
	// reliably echo) and recovered before the outbound Vertex request. Mirrors litellm.
	//
	// A realistically long, base64-shaped signature guards against id truncation in the channel.
	let sig = "CqUBAbc123def456GHI789jklMNOpqrSTUvwxYZ0123456789+/aBcDeFgHiJkLmNoPqRsTuVwXyZ==";

	// Decode: the signature must ride inside the client-facing tool_call_id, not a side field a
	// client would strip on the way back.
	let decoded = resp(json!({
		"responseId": "resp-1",
		"candidates": [{ "content": { "role": "model", "parts": [
			{ "functionCall": { "name": "get_weather", "args": { "city": "Berlin" } },
				"thoughtSignature": sig }
		]}, "finishReason": "STOP" }]
	}));
	let echoed_id = decoded["choices"][0]["message"]["tool_calls"][0]["id"]
		.as_str()
		.expect("tool call id")
		.to_string();
	assert!(
		echoed_id.contains(sig),
		"thoughtSignature must be encoded into tool_call_id (client-durable channel), got {echoed_id:?}"
	);

	// Encode: a client echoes only standard OpenAI fields (id/type/function). The signature must
	// be recovered from the id onto the Vertex functionCall part, and the raw id must not leak.
	let g = to_gemini(json!({
		"model": "gemini-3-pro",
		"messages": [
			{ "role": "user", "content": "weather in Berlin?" },
			{ "role": "assistant", "content": null, "tool_calls": [
				{ "id": echoed_id, "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"city\":\"Berlin\"}" } }
			]},
		]
	}));

	let fc_part = &g["contents"][1]["parts"][0];
	assert_eq!(fc_part["functionCall"]["name"], "get_weather");
	assert_eq!(
		fc_part["thoughtSignature"], sig,
		"thoughtSignature must be recovered from tool_call_id into the re-encoded request"
	);
	assert!(
		fc_part["functionCall"].get("id").is_none(),
		"raw tool_call_id (with embedded signature) must not leak to the Vertex functionCall"
	);
}

#[test]
fn thought_signature_parallel_first_only_round_trips() {
	// Gemini 3 attaches a thoughtSignature to (often only) the first of several parallel calls
	// (js-genai #1275). Contract is faithful passthrough: we re-send exactly what we received, a
	// signature for call 0 and NONE for call 1 - we never synthesize a missing one. Same function
	// name twice also pins order, which is load-bearing once `id` is stripped (Vertex correlates
	// functionResponse to functionCall positionally).
	let sig = "CqUBAbc123def456GHI789jklMNOpqrSTUvwxYZ0123456789+/aBcDeFgHiJkLmNoPqRsTuVwXyZ==";

	let decoded = resp(json!({
		"responseId": "resp-1",
		"candidates": [{ "content": { "role": "model", "parts": [
			{ "functionCall": { "name": "get_weather", "args": { "city": "Columbus" } },
				"thoughtSignature": sig },
			{ "functionCall": { "name": "get_weather", "args": { "city": "Berlin" } } }
		]}, "finishReason": "STOP" }]
	}));
	let calls = decoded["choices"][0]["message"]["tool_calls"]
		.as_array()
		.expect("tool_calls");
	assert_eq!(calls.len(), 2);
	let id0 = calls[0]["id"].as_str().expect("id0").to_string();
	let id1 = calls[1]["id"].as_str().expect("id1").to_string();
	assert!(id0.contains(sig), "first call id must embed its signature");
	assert!(
		!id1.contains(sig),
		"second call received no signature; its id must stay plain (no synthesis)"
	);

	// Client echoes only standard fields + the tool results, in order.
	let g = to_gemini(json!({
		"model": "gemini-3-pro",
		"messages": [
			{ "role": "user", "content": "weather in Columbus and Berlin?" },
			{ "role": "assistant", "content": null, "tool_calls": [
				{ "id": id0, "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"city\":\"Columbus\"}" } },
				{ "id": id1, "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"city\":\"Berlin\"}" } }
			]},
			{ "role": "tool", "tool_call_id": id0, "name": "get_weather", "content": "{\"temp\":15}" },
			{ "role": "tool", "tool_call_id": id1, "name": "get_weather", "content": "{\"temp\":9}" }
		]
	}));

	let model_parts = g["contents"][1]["parts"].as_array().expect("model parts");
	assert_eq!(model_parts.len(), 2);
	// Order preserved (Columbus before Berlin), signature only on the call that had one.
	assert_eq!(model_parts[0]["functionCall"]["args"]["city"], "Columbus");
	assert_eq!(
		model_parts[0]["thoughtSignature"], sig,
		"first call must carry its recovered signature"
	);
	assert!(model_parts[0]["functionCall"].get("id").is_none());
	assert_eq!(model_parts[1]["functionCall"]["args"]["city"], "Berlin");
	assert!(
		model_parts[1].get("thoughtSignature").is_none(),
		"second call had no signature; must not synthesize or emit an empty one"
	);
	assert!(model_parts[1]["functionCall"].get("id").is_none());

	// functionResponse order must mirror the calls (positional correlation, no id).
	let responses: Vec<&Value> = g["contents"][2]["parts"]
		.as_array()
		.expect("response parts")
		.iter()
		.filter_map(|p| p.get("functionResponse"))
		.collect();
	assert_eq!(responses.len(), 2);
	assert_eq!(responses[0]["response"]["content"], "{\"temp\":15}");
	assert_eq!(responses[1]["response"]["content"], "{\"temp\":9}");
	assert!(responses[0].get("id").is_none());
}

#[test]
fn out_of_order_tool_results_reorder_to_call_order() {
	// Vertex rejects `id` and correlates functionResponse to functionCall positionally, so for
	// parallel calls to the SAME function name the tool results must be re-ordered to match the
	// assistant's tool_calls order. An OpenAI client may return `tool` messages in any order (the
	// linkage is tool_call_id); without reordering, Columbus's result would feed the Berlin call.
	let g = to_gemini(json!({
		"model": "gemini-2.5-pro",
		"messages": [
			{ "role": "user", "content": "weather in Columbus and Berlin?" },
			{ "role": "assistant", "content": null, "tool_calls": [
				{ "id": "call_a", "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"city\":\"Columbus\"}" } },
				{ "id": "call_b", "type": "function",
					"function": { "name": "get_weather", "arguments": "{\"city\":\"Berlin\"}" } }
			]},
			// Returned in REVERSE of the call order (allowed by the OpenAI spec).
			{ "role": "tool", "tool_call_id": "call_b", "name": "get_weather", "content": "{\"temp\":9}" },
			{ "role": "tool", "tool_call_id": "call_a", "name": "get_weather", "content": "{\"temp\":15}" }
		]
	}));

	// Calls retain tool_calls order.
	let calls = g["contents"][1]["parts"].as_array().expect("model parts");
	assert_eq!(calls[0]["functionCall"]["args"]["city"], "Columbus");
	assert_eq!(calls[1]["functionCall"]["args"]["city"], "Berlin");

	// Responses must be reordered to match: call_a (Columbus, temp 15) first, call_b (Berlin) second.
	let responses: Vec<&Value> = g["contents"][2]["parts"]
		.as_array()
		.expect("response parts")
		.iter()
		.filter_map(|p| p.get("functionResponse"))
		.collect();
	assert_eq!(responses.len(), 2);
	assert_eq!(
		responses[0]["response"]["content"], "{\"temp\":15}",
		"call_a (Columbus) result must come first to match the call order"
	);
	assert_eq!(responses[1]["response"]["content"], "{\"temp\":9}");
	assert!(responses[0].get("id").is_none());
}

// ---------- Request: generationConfig / structured outputs / thinking ----------

#[test]
fn response_format_json_schema_passes_through_to_response_json_schema() {
	let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"response_format": { "type": "json_schema", "json_schema": {
			"name": "out", "strict": true,
			"schema": schema
		}}
	}));
	assert_eq!(
		g["generationConfig"]["responseMimeType"],
		"application/json"
	);
	// The raw schema passes through verbatim; the wrapper fields (name/strict) are dropped.
	assert_eq!(g["generationConfig"]["responseJsonSchema"], schema);
	assert!(
		g["generationConfig"].get("responseSchema").is_none(),
		"the legacy responseSchema must not be set"
	);
}

#[test]
fn response_format_json_object_sets_mime_only() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"response_format": { "type": "json_object" }
	}));
	assert_eq!(
		g["generationConfig"]["responseMimeType"],
		"application/json"
	);
	assert!(g["generationConfig"].get("responseJsonSchema").is_none());
}

/// `responseJsonSchema` natively supports $defs/$ref/additionalProperties, so a Pydantic-style
/// schema passes through verbatim — no inlining, no key stripping.
#[test]
fn response_format_passes_pydantic_defs_and_refs_through() {
	let schema = json!({
		"$defs": {
			"CalendarEvent": {
				"additionalProperties": false,
				"properties": {
					"name": { "title": "Name", "type": "string" },
					"date": { "title": "Date", "type": "string" },
					"participants": { "items": { "type": "string" }, "title": "Participants", "type": "array" }
				},
				"required": ["name", "date", "participants"],
				"title": "CalendarEvent",
				"type": "object"
			}
		},
		"additionalProperties": false,
		"properties": {
			"events": { "items": { "$ref": "#/$defs/CalendarEvent" }, "title": "Events", "type": "array" }
		},
		"required": ["events"],
		"title": "EventsList",
		"type": "object"
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

/// A real-world Pydantic payload exercising every construct the legacy `responseSchema` normalizer
/// had to rewrite: top-level `$defs`, a `$ref` nested under `anyOf[0].items`, two `{type: null}`
/// anyOf branches, `default`, and `additionalProperties: false`. All of it is valid JSON Schema,
/// so `responseJsonSchema` carries it verbatim.
#[test]
fn response_format_passes_real_dialog_question_schema_through() {
	let schema = json!({
		"$defs": {
			"SelectOption": {
				"description": "A single option for select/multi_select/boolean questions.",
				"properties": {
					"id": { "title": "Id", "type": "string" },
					"label": { "title": "Label", "type": "string" }
				},
				"required": ["id", "label"],
				"title": "SelectOption",
				"type": "object",
				"additionalProperties": false
			}
		},
		"properties": {
			"information_id": { "enum": ["2l8I2VKmjQ"], "title": "Information Id", "type": "string" },
			"question_text": { "title": "Question Text", "type": "string" },
			"question_type": {
				"enum": ["select", "multi_select", "boolean", "number", "string", "address", "timespan"],
				"title": "Question Type",
				"type": "string"
			},
			"options": {
				"anyOf": [
					{ "items": { "$ref": "#/$defs/SelectOption" }, "type": "array" },
					{ "type": "null" }
				],
				"default": null,
				"title": "Options"
			},
			"copy_value_from": {
				"anyOf": [{ "type": "string" }, { "type": "null" }],
				"default": null,
				"title": "Copy Value From"
			}
		},
		"required": ["copy_value_from", "information_id", "options", "question_text", "question_type"],
		"title": "DialogQuestionDynamic",
		"type": "object",
		"additionalProperties": false
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

/// Translate a request whose `response_format` wraps `schema`; return the egress
/// `responseJsonSchema` (raw pass-through).
fn response_json_schema(schema: Value) -> Value {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"response_format": {
			"type": "json_schema",
			"json_schema": { "name": "T", "strict": true, "schema": schema }
		}
	}));
	g["generationConfig"]["responseJsonSchema"].clone()
}

/// Tool parameters egress as `parametersJsonSchema`: `allOf` is flattened into its parent and
/// `const` becomes a single-value `enum`, at any depth; every other keyword passes through. A
/// multi-member `allOf` inlines its `$ref` members so their fields merge; a lone one keeps its `$ref`.
#[test]
fn tool_parameters_flatten_allof_and_rewrite_const() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"tools": [{ "type": "function", "function": { "name": "T", "parameters": {
			"$defs": {
				"Click": {
					"type": "object",
					"properties": { "kind": { "const": "click" }, "x": { "type": ["integer", "null"] } },
					"additionalProperties": false
				},
				"A": { "properties": { "a": { "type": "string" } }, "required": ["a"] }
			},
			"type": "object",
			"allOf": [
				{ "$ref": "#/$defs/A" },
				{ "properties": { "b": { "type": "integer", "enum": [1, 2] } }, "required": ["b"] }
			],
			"properties": {
				"event": { "allOf": [{ "$ref": "#/$defs/Click" }], "description": "the event" }
			}
		} } }]
	}));
	assert_eq!(
		g["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
		json!({
			"$defs": {
				"Click": {
					"type": "object",
					"properties": { "kind": { "enum": ["click"] }, "x": { "type": ["integer", "null"] } },
					"additionalProperties": false
				},
				"A": { "properties": { "a": { "type": "string" } }, "required": ["a"] }
			},
			"type": "object",
			"properties": {
				"event": { "$ref": "#/$defs/Click", "description": "the event" },
				"a": { "type": "string" },
				"b": { "type": "integer", "enum": [1, 2] }
			},
			"required": ["a", "b"]
		})
	);
}

/// Each `$defs` entry is normalized independently of the root, so a composition reused there is
/// inlined again; a lone `allOf` `$ref` beside the parent's own `$ref` is inlined; nested `allOf`s
/// from several members all merge; a target reached twice through one node is merged once.
#[test]
fn tool_parameters_allof_refs_are_not_dropped() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"tools": [{ "type": "function", "function": { "name": "T", "parameters": {
			"$defs": {
				"A": { "properties": { "a": { "type": "string" } }, "required": ["a"] },
				"B": { "properties": { "b": { "type": "string" } }, "required": ["b"] },
				"C": { "allOf": [{ "$ref": "#/$defs/A" }, { "$ref": "#/$defs/B" }] },
				"D": { "$ref": "#/$defs/A", "allOf": [{ "$ref": "#/$defs/B" }] },
				"E": { "allOf": [{ "allOf": [{ "$ref": "#/$defs/A" }] }, { "allOf": [{ "$ref": "#/$defs/B" }] }] },
				"L": { "allOf": [{ "$ref": "#/$defs/A" }, { "properties": { "l": { "type": "string" } } }] },
				"R": { "allOf": [{ "$ref": "#/$defs/A" }, { "properties": { "r": { "type": "string" } } }] },
				"F": { "allOf": [{ "$ref": "#/$defs/L" }, { "$ref": "#/$defs/R" }] }
			},
			"type": "object",
			"allOf": [{ "$ref": "#/$defs/A" }, { "$ref": "#/$defs/B" }]
		} } }]
	}));
	assert_eq!(
		g["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
		json!({
			"$defs": {
				"A": { "properties": { "a": { "type": "string" } }, "required": ["a"] },
				"B": { "properties": { "b": { "type": "string" } }, "required": ["b"] },
				"C": {
					"properties": { "a": { "type": "string" }, "b": { "type": "string" } },
					"required": ["a", "b"]
				},
				"D": { "$ref": "#/$defs/A", "properties": { "b": { "type": "string" } }, "required": ["b"] },
				"E": {
					"properties": { "a": { "type": "string" }, "b": { "type": "string" } },
					"required": ["a", "b"]
				},
				"L": {
					"properties": { "a": { "type": "string" }, "l": { "type": "string" } },
					"required": ["a"]
				},
				"R": {
					"properties": { "a": { "type": "string" }, "r": { "type": "string" } },
					"required": ["a"]
				},
				"F": {
					"properties": {
						"a": { "type": "string" },
						"l": { "type": "string" },
						"r": { "type": "string" }
					},
					"required": ["a"]
				}
			},
			"type": "object",
			"properties": { "a": { "type": "string" }, "b": { "type": "string" } },
			"required": ["a", "b"]
		})
	);
}

// Case 1: additionalProperties: false must be preserved at every level (responseJsonSchema
// supports it natively).
#[test]
fn response_json_schema_preserves_additional_properties_false() {
	let s = response_json_schema(json!({
		"type": "object",
		"additionalProperties": false,
		"properties": {
			"inner": {
				"type": "object",
				"additionalProperties": false,
				"properties": { "a": { "type": "string" } }
			}
		}
	}));
	assert_eq!(
		s["additionalProperties"], false,
		"top-level additionalProperties: false must be preserved: {s}"
	);
	assert_eq!(
		s["properties"]["inner"]["additionalProperties"], false,
		"nested additionalProperties: false must be preserved: {s}"
	);
}

// Case 5: string formats pass through to Gemini.
#[test]
fn response_json_schema_keeps_formats() {
	let schema = json!({
		"type": "object",
		"additionalProperties": false,
		"properties": {
			"when": { "type": "string", "format": "date-time" },
			"day": { "type": "string", "format": "date" },
			"at": { "type": "string", "format": "time" },
			"id": { "type": "string", "format": "uuid" },
			"mail": { "type": "string", "format": "email" },
			"big": { "type": "integer", "format": "int64" }
		}
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

// Case 11: Dict[str, X] emits a typed `additionalProperties` schema. responseJsonSchema supports
// it natively, so both the boolean false form and the Schema-object form pass through.
#[test]
fn response_json_schema_preserves_open_dict_additional_properties() {
	let s = response_json_schema(json!({
		"type": "object",
		"additionalProperties": false,
		"properties": {
			"meta": { "type": "object", "additionalProperties": { "type": "string" } }
		}
	}));
	assert_eq!(
		s["additionalProperties"], false,
		"top-level additionalProperties: false must be preserved: {s}"
	);
	assert_eq!(
		s["properties"]["meta"]["additionalProperties"]["type"], "string",
		"Schema-object form of additionalProperties must be preserved: {s}"
	);
}

// Case 11b: Dict[str, Model] puts a $ref under additionalProperties. responseJsonSchema resolves
// $defs/$ref server-side, so both pass through untouched.
#[test]
fn response_json_schema_keeps_ref_under_additional_properties() {
	let schema = json!({
		"$defs": {
			"Person": {
				"type": "object",
				"properties": { "name": { "type": "string" } },
				"required": ["name"]
			}
		},
		"type": "object",
		"properties": {
			"people": { "type": "object", "additionalProperties": { "$ref": "#/$defs/Person" } }
		}
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

// Case 11c: Dict[str, Optional[str]] puts an anyOf null branch under additionalProperties.
// `{"type": "null"}` is valid JSON Schema, so responseJsonSchema carries it verbatim.
#[test]
fn response_json_schema_keeps_native_null_unions() {
	let schema = json!({
		"type": "object",
		"properties": {
			"meta": {
				"type": "object",
				"additionalProperties": { "anyOf": [{ "type": "string" }, { "type": "null" }] }
			}
		}
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

// Case 11d: an empty-object additionalProperties means "anything goes" and passes through as-is.
#[test]
fn response_json_schema_leaves_empty_additional_properties_alone() {
	let s = response_json_schema(json!({
		"type": "object",
		"properties": { "meta": { "type": "object", "additionalProperties": {} } }
	}));
	assert_eq!(
		s["properties"]["meta"]["additionalProperties"],
		json!({}),
		"empty additionalProperties must stay empty: {s}"
	);
}

#[test]
fn reasoning_effort_maps_to_thinking_level_on_gemini_3() {
	let g = to_gemini(json!({
		"model": "gemini-3-pro",
		"messages": [{ "role": "user", "content": "x" }],
		"reasoning_effort": "high"
	}));
	assert_eq!(
		g["generationConfig"]["thinkingConfig"]["thinkingLevel"],
		"high"
	);
}

#[test]
fn reasoning_effort_maps_to_thinking_level_on_gemma_4() {
	// Gemma 4 on the Gemini API only supports the binary `minimal` (off) / `high` (on)
	// thinking levels and rejects thinkingBudget with "Thinking budget is not supported
	// for this model." (agentgateway#4148). `none` maps to `minimal` because omitting
	// thinkingConfig leaves Gemma 4 thinking enabled. Matching is by family substring,
	// so any gemma-4-* variant (including a `models/` prefix) takes this path.
	// Full Gemma 4 family as documented, plus a `models/`-prefixed variant to prove
	// matching is by family substring rather than exact model id.
	for model in [
		"gemma-4-e2b-it",
		"gemma-4-e4b-it",
		"gemma-4-26b-a4b-it",
		"gemma-4-31b-it",
		"models/gemma-4-31b-it",
	] {
		for (effort, level) in [
			("none", "minimal"),
			("minimal", "minimal"),
			("low", "minimal"),
			("medium", "high"),
			("high", "high"),
			("xhigh", "high"),
			("max", "high"),
		] {
			let g = to_gemini(json!({
				"model": model,
				"messages": [{ "role": "user", "content": "x" }],
				"reasoning_effort": effort
			}));
			let tc = &g["generationConfig"]["thinkingConfig"];
			assert_eq!(tc["thinkingLevel"], level, "{model} effort={effort}: {g}");
			assert!(
				tc.get("thinkingBudget").is_none(),
				"{model} effort={effort} must not send thinkingBudget: {g}"
			);
		}
	}
}

#[test]
fn reasoning_effort_maps_to_thinking_level_on_gemini_4() {
	// Gemini 4 (e.g. gemini-4-argon) rejects the legacy numeric thinkingBudget
	// ("Thinking budget is not supported for this model. Use thinkingLevel
	// instead.") and supports low/medium/high but has no `minimal` level, so
	// `minimal` clamps up to `low`.
	for (effort, level) in [
		("minimal", "low"),
		("low", "low"),
		("medium", "medium"),
		("high", "high"),
		("xhigh", "high"),
		("max", "high"),
	] {
		let g = to_gemini(json!({
			"model": "gemini-4-argon",
			"messages": [{ "role": "user", "content": "x" }],
			"reasoning_effort": effort
		}));
		let tc = &g["generationConfig"]["thinkingConfig"];
		assert_eq!(tc["thinkingLevel"], level, "effort={effort}: {g}");
		assert!(
			tc.get("thinkingBudget").is_none(),
			"effort={effort} must not send thinkingBudget: {g}"
		);
	}
}

#[test]
fn reasoning_effort_none_omits_thinking_config_on_gemini_4() {
	// Gemini 4 has no off level, so `none` keeps the default behavior of
	// omitting thinkingConfig instead of sending an unsupported `minimal`.
	let g = to_gemini(json!({
		"model": "gemini-4-argon",
		"messages": [{ "role": "user", "content": "x" }],
		"reasoning_effort": "none"
	}));
	let gc = g.get("generationConfig");
	assert!(gc.is_none() || gc.unwrap().get("thinkingConfig").is_none());
}

#[test]
fn reasoning_effort_maps_to_thinking_budget_on_gemini_25() {
	for (effort, budget) in [("high", 4096), ("xhigh", 8192), ("max", 16384)] {
		let g = to_gemini(json!({
			"model": "gemini-2.5-flash",
			"messages": [{ "role": "user", "content": "x" }],
			"reasoning_effort": effort
		}));
		assert_eq!(
			g["generationConfig"]["thinkingConfig"]["thinkingBudget"],
			budget
		);
	}
}

#[test]
fn reasoning_effort_none_omits_thinking_config() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"reasoning_effort": "none"
	}));
	let gc = g.get("generationConfig");
	assert!(gc.is_none() || gc.unwrap().get("thinkingConfig").is_none());
}

// ---------- Request: cachedContent / labels ----------

#[test]
fn cached_content_strips_conflicting_fields() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "system", "content": "sys" }, { "role": "user", "content": "x" }],
		"tools": [{ "type": "function", "function": { "name": "f" } }],
		"tool_choice": "auto",
		"cachedContent": "projects/p/locations/l/cachedContents/abc"
	}));
	assert_eq!(
		g["cachedContent"],
		"projects/p/locations/l/cachedContents/abc"
	);
	assert!(g.get("systemInstruction").is_none() || g["systemInstruction"].is_null());
	assert!(g["tools"].as_array().map(|a| a.is_empty()).unwrap_or(true));
	assert!(g.get("toolConfig").is_none() || g["toolConfig"].is_null());
}

#[test]
fn labels_pass_through_at_top_level() {
	let g = to_gemini(json!({
		"model": "gemini-2.5-flash",
		"messages": [{ "role": "user", "content": "x" }],
		"labels": { "team": "ai" }
	}));
	assert_eq!(g["labels"]["team"], "ai");
}

// ---------- Response: content / reasoning / tool calls ----------

#[test]
fn response_reasoning_keys_off_thought_flag_only() {
	// Reasoning is identified solely by `thought: true`. A plain text part is content even if it
	// happens to start with "THOUGHT:" (no literal-prefix heuristic).
	let r = resp(json!({
		"candidates": [{ "content": { "role": "model", "parts": [
			{ "text": "the plan", "thought": true },
			{ "text": "THOUGHT: not a marker" }
		]}, "finishReason": "STOP" }]
	}));
	assert_eq!(r["choices"][0]["message"]["reasoning_content"], "the plan");
	assert_eq!(
		r["choices"][0]["message"]["content"], "THOUGHT: not a marker",
		"a literal THOUGHT: prefix without the thought flag must stay as content"
	);
}

#[test]
fn response_synthesizes_tool_call_id_when_absent() {
	let r = resp(json!({
		"responseId": "resp-abc",
		"candidates": [{ "content": { "role": "model", "parts": [
			{ "functionCall": { "name": "a", "args": {} } },
			{ "functionCall": { "name": "a", "args": {} } }
		]}, "finishReason": "STOP" }]
	}));
	let calls = r["choices"][0]["message"]["tool_calls"].as_array().unwrap();
	// Parallel identical calls get distinct positional ids.
	assert_eq!(calls[0]["id"], "call_resp-abc_0");
	assert_eq!(calls[1]["id"], "call_resp-abc_1");
}

// ---------- Response: finishReason table / usage ----------

#[test]
fn finish_reason_mapping_table() {
	let cases = [
		("MAX_TOKENS", "length"),
		("SAFETY", "content_filter"),
		("RECITATION", "content_filter"),
		("LANGUAGE", "content_filter"),
		("BLOCKLIST", "content_filter"),
		("PROHIBITED_CONTENT", "content_filter"),
		("SPII", "content_filter"),
		("UNEXPECTED_TOOL_CALL", "content_filter"),
		("TOO_MANY_TOOL_CALLS", "content_filter"),
		("IMAGE_SAFETY", "content_filter"),
		("MALFORMED_FUNCTION_CALL", "stop"),
		("OTHER", "stop"),
		("FINISH_REASON_UNSPECIFIED", "stop"),
		("SOME_FUTURE_VALUE", "stop"),
	];
	for (gemini, openai) in cases {
		let r = resp(json!({
			"candidates": [{ "content": { "role": "model", "parts": [{ "text": "x" }] },
				"finishReason": gemini }]
		}));
		assert_eq!(
			r["choices"][0]["finish_reason"], openai,
			"{gemini} should map to {openai}"
		);
	}
}

#[test]
fn usage_maps_cached_and_reasoning_tokens() {
	let r = resp(json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "x" }] },
			"finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100, "candidatesTokenCount": 50, "totalTokenCount": 150,
			"cachedContentTokenCount": 30, "thoughtsTokenCount": 20
		}
	}));
	assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 30);
	assert_eq!(
		r["usage"]["completion_tokens_details"]["reasoning_tokens"],
		20
	);
}

#[test]
fn cel_usage_fields_match_usage_metadata() {
	// The CEL/log token fields (via to_llm_response) come from Gemini's usageMetadata, with
	// output normalized to the cross-provider convention: candidates + thoughts (Gemini
	// reports them disjointly, other providers include reasoning in output).
	let r = llm_resp(json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "x" }] },
			"finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100, "candidatesTokenCount": 50, "totalTokenCount": 170,
			"cachedContentTokenCount": 30, "thoughtsTokenCount": 20
		}
	}));
	assert_eq!(r.input_tokens, Some(100));
	assert_eq!(r.output_tokens, Some(70));
	assert_eq!(r.total_tokens, Some(170));
	assert_eq!(r.cached_input_tokens, Some(30));
	assert_eq!(r.reasoning_tokens, Some(20));
}

// ---------- Streaming ----------

/// Feed one Gemini stream chunk through the per-stream translator and return the
/// emitted OpenAI chunk as JSON (`None` when the chunk produces nothing).
fn stream_chunk(state: &mut to_completions::StreamState, v: Value) -> Option<Value> {
	let chunk: vg::GenerateContentResponse =
		serde_json::from_value(v).expect("valid gemini stream chunk");
	state
		.translate(&chunk)
		.map(|sr| serde_json::to_value(sr).expect("serialize stream response"))
}

#[test]
fn streaming_thought_and_answer_split() {
	let mut s = to_completions::StreamState::new();
	let c = stream_chunk(
		&mut s,
		json!({ "candidates": [{ "content": { "role": "model", "parts": [
			{ "text": "thinking", "thought": true },
			{ "text": "answer" }
		]}}]}),
	)
	.unwrap();
	assert_eq!(c["choices"][0]["delta"]["reasoning_content"], "thinking");
	assert_eq!(c["choices"][0]["delta"]["content"], "answer");
}

#[test]
fn streaming_tool_call_has_id_index_and_overrides_finish() {
	let mut s = to_completions::StreamState::new();
	let c = stream_chunk(
		&mut s,
		json!({
			"responseId": "r1",
			"candidates": [{ "content": { "role": "model", "parts": [
				{ "functionCall": { "name": "get_weather", "args": { "city": "Berlin" } } }
			]}, "finishReason": "STOP" }]
		}),
	)
	.unwrap();
	let tc = &c["choices"][0]["delta"]["tool_calls"][0];
	assert_eq!(tc["index"], 0);
	assert_eq!(tc["id"], "call_r1_0");
	assert_eq!(tc["function"]["name"], "get_weather");
	assert_eq!(tc["function"]["arguments"], "{\"city\":\"Berlin\"}");
	// STOP is overridden to tool_calls when the candidate carries a function call.
	assert_eq!(c["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn streaming_preserves_native_tool_call_id() {
	let mut s = to_completions::StreamState::new();
	let c = stream_chunk(
		&mut s,
		json!({ "candidates": [{ "content": { "role": "model", "parts": [
			{ "functionCall": { "id": "fc_native", "name": "a", "args": {} } }
		]}}]}),
	)
	.unwrap();
	assert_eq!(c["choices"][0]["delta"]["tool_calls"][0]["id"], "fc_native");
}

#[test]
fn streaming_tool_call_id_embeds_thought_signature() {
	// Streaming must embed each functionCall's thoughtSignature into its tool_call id exactly like
	// the non-streaming path, or the next turn 400s ("Function call is missing a thought_signature
	// ... position N"). Parallel calls in one chunk mirror the production failure. Cf. litellm #16895.
	let sig0 = "STREAM_SIG_ZERO_abc123==";
	let sig1 = "STREAM_SIG_ONE_def456==";
	let mut s = to_completions::StreamState::new();
	let c = stream_chunk(
		&mut s,
		json!({ "candidates": [{ "content": { "role": "model", "parts": [
			{ "functionCall": { "name": "get_weather", "args": { "city": "Columbus" } },
				"thoughtSignature": sig0 },
			{ "functionCall": { "name": "get_weather", "args": { "city": "Berlin" } },
				"thoughtSignature": sig1 }
		]}}]}),
	)
	.unwrap();
	let tcs = c["choices"][0]["delta"]["tool_calls"]
		.as_array()
		.expect("tool_calls");
	assert_eq!(tcs.len(), 2);
	let id0 = tcs[0]["id"].as_str().expect("id0");
	let id1 = tcs[1]["id"].as_str().expect("id1");
	assert!(
		id0.contains(sig0),
		"first streamed tool_call id must embed its signature, got {id0:?}"
	);
	assert!(
		id1.contains(sig1),
		"second streamed tool_call id must embed its signature, got {id1:?}"
	);
}

#[test]
fn streaming_trailing_usage_chunk_has_empty_choices() {
	let mut s = to_completions::StreamState::new();
	// Consume the role on a content chunk, then a usage-only trailing chunk.
	stream_chunk(
		&mut s,
		json!({ "candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] } }] }),
	);
	let c = stream_chunk(
		&mut s,
		json!({ "usageMetadata": {
			"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7,
			"thoughtsTokenCount": 1, "cachedContentTokenCount": 3
		}}),
	)
	.unwrap();
	assert!(c["choices"].as_array().unwrap().is_empty());
	assert_eq!(c["usage"]["prompt_tokens"], 5);
	// completion_tokens includes thoughts (OpenAI semantics); the breakdown stays in details.
	assert_eq!(c["usage"]["completion_tokens"], 3);
	assert_eq!(c["usage"]["total_tokens"], 7);
	assert_eq!(
		c["usage"]["completion_tokens_details"]["reasoning_tokens"],
		1
	);
	assert_eq!(c["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
}

#[test]
fn streaming_usage_suppressed_on_interim_content_chunks() {
	let mut s = to_completions::StreamState::new();
	// Real Gemini shape: cumulative usageMetadata rides on an interim content chunk. The client must
	// not see usage there, or clients that sum per-chunk usage over-count.
	let c1 = stream_chunk(
		&mut s,
		json!({
			"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] } }],
			"usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6 }
		}),
	)
	.unwrap();
	assert!(
		c1["usage"].is_null(),
		"interim content chunk must not carry usage"
	);
	assert_eq!(c1["choices"][0]["delta"]["content"], "hi");

	// The final chunk (carrying finish_reason) surfaces the single, final cumulative usage.
	let c2 = stream_chunk(
		&mut s,
		json!({
			"candidates": [{ "content": { "role": "model", "parts": [{ "text": "!" }] },
				"finishReason": "STOP" }],
			"usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7 }
		}),
	)
	.unwrap();
	assert_eq!(c2["usage"]["total_tokens"], 7);
	assert_eq!(c2["choices"][0]["finish_reason"], "stop");
}

#[test]
fn response_json_schema_gets_no_property_ordering() {
	// Issue #4227 is fixed by responseJsonSchema itself: the schema must egress byte-for-byte,
	// with nothing injected.
	let schema = json!({
		"type": "object",
		"properties": {
			"name": { "type": "string" },
			"when": { "type": "string" }
		},
		"required": ["name"]
	});
	assert_eq!(response_json_schema(schema.clone()), schema);
}

// ---------- Native Gemini inbound: SSE passthrough with usage extraction ----------

mod passthrough {
	use std::sync::{Arc, Mutex};

	use http_body_util::BodyExt;

	use super::*;
	use crate::{
		CacheTokenConvention, InputFormat, LLMInfo, LLMRequest, LLMResponse, LogContentFields,
		StreamingUsageGuard, StreamingUsageReporter,
	};

	pub(super) struct Capture(pub(super) Arc<Mutex<LLMInfo>>);

	impl StreamingUsageReporter for Capture {
		fn update(&self, f: &mut dyn FnMut(&mut LLMInfo)) {
			f(&mut self.0.lock().unwrap())
		}
		fn report_usage(&mut self) {}
	}

	pub(super) fn captured_info() -> Arc<Mutex<LLMInfo>> {
		Arc::new(Mutex::new(LLMInfo {
			request: LLMRequest {
				input_format: InputFormat::Gemini,
				cache_convention: CacheTokenConvention::pending(),
				request_model: "gemini-2.5-flash".into(),
				provider: "gcp.vertex_ai".into(),
				streaming: true,
				..Default::default()
			},
			response: LLMResponse::default(),
		}))
	}

	#[tokio::test]
	async fn passthrough_stream_forwards_bytes_and_extracts_final_usage() {
		// Cumulative usageMetadata on every chunk; the last SSE event carries the totals.
		let input = concat!(
			"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"reason\",\"thought\":true},{\"text\":\"Hel\"}]}}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":1,\"totalTokenCount\":8},",
			"\"modelVersion\":\"gemini-2.5-flash\",\"responseId\":\"r1\",\"someNewField\":true}\n\n",
			"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"lo\"}]},\"finishReason\":\"STOP\"}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":4,\"totalTokenCount\":13,\"thoughtsTokenCount\":2},",
			"\"modelVersion\":\"gemini-2.5-flash\",\"responseId\":\"r1\"}\n\n",
		);
		let captured = captured_info();
		let out = passthrough_stream(
			agent_http::Body::from(input),
			1024 * 1024,
			StreamingUsageGuard::new(Box::new(Capture(captured.clone()))),
			LogContentFields {
				completion: true,
				tool_calls: false,
			},
		)
		.collect()
		.await
		.expect("collect stream")
		.to_bytes();

		assert_eq!(
			out.as_ref(),
			input.as_bytes(),
			"stream must pass through byte-for-byte"
		);
		let info = captured.lock().unwrap();
		assert_eq!(info.response.input_tokens, Some(7));
		assert_eq!(
			info.response.output_tokens,
			Some(6),
			"last event wins; candidates + thoughts"
		);
		assert_eq!(info.response.total_tokens, Some(13));
		assert_eq!(info.response.reasoning_tokens, Some(2));
		assert_eq!(
			info.response.provider_model.as_deref(),
			Some("gemini-2.5-flash")
		);
		assert!(info.response.first_token.is_some());
		assert_eq!(
			info.response.completion,
			Some(vec!["Hello".to_string()]),
			"visible text accumulates across chunks, thought text excluded"
		);
	}

	#[tokio::test]
	async fn passthrough_stream_keeps_usage_from_before_disconnect() {
		// Simulates an early cut: only the first (interim) event arrives.
		let input = concat!(
			"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]}}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":1,\"totalTokenCount\":8}}\n\n",
		);
		let captured = captured_info();
		let out = passthrough_stream(
			agent_http::Body::from(input),
			1024 * 1024,
			StreamingUsageGuard::new(Box::new(Capture(captured.clone()))),
			LogContentFields::default(),
		)
		.collect()
		.await
		.expect("collect stream")
		.to_bytes();

		assert_eq!(out.as_ref(), input.as_bytes());
		let info = captured.lock().unwrap();
		assert_eq!(info.response.input_tokens, Some(7));
		assert_eq!(info.response.output_tokens, Some(1));
		assert_eq!(info.response.total_tokens, Some(8));
		assert_eq!(
			info.response.completion, None,
			"completion logging disabled"
		);
	}

	fn body_from_frames(frames: &[&str]) -> agent_http::Body {
		let frames: Vec<Result<bytes::Bytes, std::convert::Infallible>> = frames
			.iter()
			.map(|f| Ok(bytes::Bytes::copy_from_slice(f.as_bytes())))
			.collect();
		agent_http::Body::from_stream(futures_util::stream::iter(frames))
	}

	async fn run_passthrough(body: agent_http::Body, captured: &Arc<Mutex<LLMInfo>>) -> bytes::Bytes {
		passthrough_stream(
			body,
			1024 * 1024,
			StreamingUsageGuard::new(Box::new(Capture(captured.clone()))),
			LogContentFields {
				completion: true,
				tool_calls: false,
			},
		)
		.collect()
		.await
		.expect("collect stream")
		.to_bytes()
	}

	/// Real Vertex chunking splits SSE events across TCP frames; the passthrough must reassemble
	/// events for usage extraction without altering what the client receives.
	#[tokio::test]
	async fn passthrough_stream_reassembles_events_split_across_frames() {
		let frames = [
			"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\"}]}}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":1,\"totalTokenCount\":8},",
			"\"modelVersion\":\"gemini-2.5-flash\"}\n",
			"\ndata: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[",
			"{\"functionCall\":{\"name\":\"get_weather\",\"id\":\"fc_1\",\"args\":{\"city\":\"Berlin\"}},",
			"\"thoughtSignature\":\"sig\"},{\"text\":\"lo\"}]},\"finishReason\":\"STOP\"}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":5,\"totalTokenCount\":12}}\n\n",
		];
		let captured = captured_info();
		let out = run_passthrough(body_from_frames(&frames), &captured).await;

		assert_eq!(out.as_ref(), frames.concat().as_bytes());
		let info = captured.lock().unwrap();
		assert_eq!(info.response.output_tokens, Some(5));
		assert_eq!(info.response.total_tokens, Some(12));
		assert_eq!(info.response.completion, Some(vec!["Hello".to_string()]));
	}

	/// An unparseable event must not poison the stream: the bytes still reach the client and the
	/// usage from the events around it is still recorded.
	#[tokio::test]
	async fn passthrough_stream_tolerates_malformed_events() {
		let input = concat!(
			"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]}}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":1,\"totalTokenCount\":8}}\n\n",
			"data: {not json at all\n\n",
			"data: {\"candidates\":[{\"finishReason\":\"STOP\"}],",
			"\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":2,\"totalTokenCount\":9}}\n\n",
		);
		let captured = captured_info();
		let out = run_passthrough(agent_http::Body::from(input), &captured).await;

		assert_eq!(out.as_ref(), input.as_bytes());
		let info = captured.lock().unwrap();
		assert_eq!(info.response.total_tokens, Some(9), "last valid event wins");
		assert_eq!(info.response.completion, Some(vec!["Hi".to_string()]));
	}

	/// A body that never completes an SSE event — the JSON-array variant Google serves without
	/// `alt=sse`, or a stream cut mid-event — surfaces as a stream error at EOF rather than as a
	/// silently-truncated success. Same strict `json_passthrough` behaviour as the completions,
	/// messages, and responses passthroughs; requests are what keep it unreachable, since
	/// `process_gemini_request` rejects `:streamGenerateContent` without `alt=sse` with a 400.
	#[tokio::test]
	async fn passthrough_stream_errors_on_bodies_that_are_not_sse() {
		let non_sse = r#"[{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}]"#;
		let truncated = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\"";
		for input in [non_sse, truncated] {
			let captured = captured_info();
			let err = passthrough_stream(
				agent_http::Body::from(input),
				1024 * 1024,
				StreamingUsageGuard::new(Box::new(Capture(captured.clone()))),
				LogContentFields::default(),
			)
			.collect()
			.await
			.expect_err("a body with no complete SSE event must not report success");
			assert!(
				err.to_string().contains("input ended inside an SSE event"),
				"{err}"
			);
			assert_eq!(captured.lock().unwrap().response.total_tokens, None);
		}
	}
}

// ---------- Request: Anthropic Messages -> Gemini ----------
//
// These cover the behaviours the design pins as unambiguous. Thinking-config bucketing, the
// streaming terminator and the `tool_result.is_error` envelope are deliberately NOT covered here:
// they are open questions, and encoding a guess as a test would bake it in.

#[test]
fn msg_tool_result_recovers_function_name() {
	// Gemini's functionResponse REQUIRES `name`, but Anthropic's tool_result carries only
	// `tool_use_id`. So the translator must prepass the message list building id -> name from the
	// tool_use blocks. Putting an id in `name` instead violates the Gemini contract and makes the
	// model return EMPTY responses rather than erroring, so this fails silently if we get it wrong.
	// No analogue on the completions path, where the `tool` message carries `name` directly.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "user", "content": "Weather in Berlin?" },
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_1", "name": "get_weather",
					"input": { "location": "Berlin" } }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temp\":9}" }
			]}
		],
		"tools": [{
			"name": "get_weather",
			"description": "Get the current weather in a location",
			"input_schema": { "type": "object", "properties": { "location": { "type": "string" } } }
		}]
	}));

	let fr = &g["contents"][2]["parts"][0]["functionResponse"];
	assert_eq!(
		fr["name"], "get_weather",
		"functionResponse.name must be recovered from the matching tool_use, got: {g}"
	);
}

#[test]
fn msg_omits_id_on_function_parts() {
	// Same Vertex constraint as the completions path: `id` on functionCall/functionResponse is a
	// hard 400 ("Unknown name \"id\" ... Cannot find field"). Anthropic ids must be stripped, not
	// forwarded.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {} }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "ok" }
			]}
		]
	}));

	let fc = &g["contents"][0]["parts"][0]["functionCall"];
	assert!(
		fc.get("id").is_none(),
		"functionCall must not carry `id`: Vertex rejects it, got: {fc}"
	);
	let fr = &g["contents"][1]["parts"][0]["functionResponse"];
	assert!(
		fr.get("id").is_none(),
		"functionResponse must not carry `id`: Vertex rejects it, got: {fr}"
	);
}

#[test]
fn msg_out_of_order_tool_results_reorder_to_call_order() {
	// Because `id` is stripped, Vertex correlates functionResponse to functionCall POSITIONALLY.
	// Anthropic clients have no ordering obligation (linkage is tool_use_id), so results may arrive
	// in any order and must be reordered to match the call order.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {} },
				{ "type": "tool_use", "id": "toolu_b", "name": "get_time", "input": {} }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_b", "content": "12:00" },
				{ "type": "tool_result", "tool_use_id": "toolu_a", "content": "9C" }
			]}
		]
	}));

	let parts = &g["contents"][1]["parts"];
	assert_eq!(
		parts[0]["functionResponse"]["name"], "get_weather",
		"first functionResponse must match the first functionCall, got: {parts}"
	);
	assert_eq!(
		parts[1]["functionResponse"]["name"], "get_time",
		"second functionResponse must match the second functionCall, got: {parts}"
	);
}

#[test]
fn msg_thought_signature_round_trips_through_tool_use_id() {
	// Gemini 3 hard-400s on the next turn if a functionCall's thoughtSignature isn't echoed back.
	// Anthropic's tool_use block has no signature field, so (as on the completions path) the
	// signature rides inside the client-durable id and is recovered before the outbound request.
	let g = to_gemini_msg(json!({
		"model": "gemini-3-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_1__thought__SIG", "name": "get_weather",
					"input": {} }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_1__thought__SIG", "content": "ok" }
			]}
		]
	}));

	let part = &g["contents"][0]["parts"][0];
	assert_eq!(
		part["thoughtSignature"], "SIG",
		"thoughtSignature must be recovered from the tool_use id, got: {part}"
	);
	assert!(
		part["functionCall"].get("id").is_none(),
		"the id carrying the signature must still be stripped, got: {part}"
	);
	// Name recovery must key on the BASE id, after the __thought__ suffix is split off.
	assert_eq!(
		g["contents"][1]["parts"][0]["functionResponse"]["name"], "get_weather",
		"name recovery must use the base id, not the signature-suffixed one, got: {g}"
	);
}

#[test]
fn msg_thinking_block_becomes_thought_part_with_signature() {
	// The Messages shape's one advantage over Completions: `thinking` has a first-class signature
	// slot, so reasoning round-trips without the id-smuggling hack. Note `decode_parts` currently
	// discards TextPart.thought_signature, so the response direction needs extending too.
	let g = to_gemini_msg(json!({
		"model": "gemini-3-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "assistant", "content": [
				{ "type": "thinking", "thinking": "reasoning here", "signature": "SIG" },
				{ "type": "text", "text": "answer" }
			]}
		]
	}));

	let parts = &g["contents"][0]["parts"];
	assert_eq!(parts[0]["text"], "reasoning here");
	assert_eq!(
		parts[0]["thought"], true,
		"a thinking block must become a thought part, got: {parts}"
	);
	assert_eq!(
		parts[0]["thoughtSignature"], "SIG",
		"the thinking block signature must be preserved, got: {parts}"
	);
	assert_eq!(
		parts[1]["text"], "answer",
		"thought and text ordering must be preserved, got: {parts}"
	);
}

// ---------- Response: Messages (to_messages) ----------

fn msg_resp(v: Value) -> Value {
	let bytes = gemini_response_bytes(v);
	let out = to_messages::translate_response(&bytes).expect("translate_response ok");
	let serialized = out.serialize().expect("serialize");
	serde_json::from_slice(&serialized).expect("valid json")
}

#[test]
fn msg_resp_basic_text() {
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [{ "text": "hello" }] },
			"finishReason": "STOP"
		}],
		"usageMetadata": {
			"promptTokenCount": 10,
			"candidatesTokenCount": 5,
			"totalTokenCount": 15
		}
	}));
	assert_eq!(r["role"], "assistant");
	assert_eq!(r["stop_reason"], "end_turn");
	assert_eq!(r["content"][0]["type"], "text");
	assert_eq!(r["content"][0]["text"], "hello");
	assert_eq!(r["usage"]["input_tokens"], 10);
	assert_eq!(r["usage"]["output_tokens"], 5);
}

#[test]
fn msg_resp_tool_use_stop_reason() {
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [
				{ "functionCall": { "name": "get_weather", "args": { "city": "Berlin" } } }
			]},
			"finishReason": "STOP"
		}]
	}));
	assert_eq!(r["stop_reason"], "tool_use");
	assert_eq!(r["content"][0]["type"], "tool_use");
	assert_eq!(r["content"][0]["name"], "get_weather");
	assert_eq!(r["content"][0]["input"]["city"], "Berlin");
}

#[test]
fn msg_resp_max_tokens_stop_reason() {
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [{ "text": "..." }] },
			"finishReason": "MAX_TOKENS"
		}]
	}));
	assert_eq!(r["stop_reason"], "max_tokens");
}

#[test]
fn msg_resp_safety_block_is_refusal() {
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [{ "text": "blocked" }] },
			"finishReason": "SAFETY"
		}]
	}));
	assert_eq!(r["stop_reason"], "refusal");
}

#[test]
fn msg_resp_prompt_block_is_refusal_with_empty_content() {
	let r = msg_resp(json!({
		"candidates": [],
		"promptFeedback": { "blockReason": "SAFETY" }
	}));
	assert_eq!(r["stop_reason"], "refusal");
	assert_eq!(r["content"].as_array().unwrap().len(), 0);
}

#[test]
fn msg_resp_thinking_block_emission_order() {
	// Thinking → Text → ToolUse
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [
				{ "text": "thought here", "thought": true, "thoughtSignature": "SIG" },
				{ "text": "answer" },
				{ "functionCall": { "name": "tool_a", "args": {} } }
			]},
			"finishReason": "STOP"
		}]
	}));
	let content = &r["content"];
	assert_eq!(content[0]["type"], "thinking");
	assert_eq!(content[0]["thinking"], "thought here");
	assert_eq!(content[0]["signature"], "SIG");
	assert_eq!(content[1]["type"], "text");
	assert_eq!(content[1]["text"], "answer");
	assert_eq!(content[2]["type"], "tool_use");
}

#[test]
fn msg_resp_unsigned_thought_uses_empty_signature() {
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [
				{ "text": "thinking", "thought": true }
			]},
			"finishReason": "STOP"
		}]
	}));
	assert_eq!(r["content"][0]["type"], "thinking");
	// unsigned (Gemini 2.5) thought has empty signature, not null
	assert_eq!(r["content"][0]["signature"], "");
}

#[test]
fn msg_resp_usage_subtracts_cached_tokens() {
	let r = msg_resp(json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] }, "finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100,
			"candidatesTokenCount": 20,
			"cachedContentTokenCount": 30
		}
	}));
	// input_tokens should NOT double-count the cache: 100 - 30 = 70
	assert_eq!(r["usage"]["input_tokens"], 70);
	assert_eq!(r["usage"]["output_tokens"], 20);
	assert_eq!(r["usage"]["cache_read_input_tokens"], 30);
}

#[test]
fn msg_resp_llm_response_usage_matches_wire_usage() {
	let r = to_messages::translate_response(&gemini_response_bytes(json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] }, "finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100,
			"candidatesTokenCount": 20,
			"totalTokenCount": 120,
			"cachedContentTokenCount": 30
		}
	})))
	.expect("translate_response ok")
	.to_llm_response(crate::LogContentFields::default());

	assert_eq!(r.input_tokens, Some(70), "cache-excluded, matches the wire");
	assert_eq!(r.output_tokens, Some(20));
	assert_eq!(r.cached_input_tokens, Some(30));
}

/// Gemini reports `candidatesTokenCount` and `thoughtsTokenCount` disjointly, but Anthropic's
/// `output_tokens` includes thinking. Reporting candidates alone under-reports the answer by the
/// whole thinking budget, and `amend_tokens` bills off this number.
#[test]
fn msg_resp_output_tokens_include_thinking() {
	let r = msg_resp(json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] }, "finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100,
			"candidatesTokenCount": 20,
			"totalTokenCount": 145,
			"thoughtsTokenCount": 25
		}
	}));
	assert_eq!(r["usage"]["input_tokens"], 100);
	assert_eq!(r["usage"]["output_tokens"], 45, "20 answer + 25 thinking");
}

/// One response, three readings of its usage: buffered Messages, streamed Messages, and the
/// completions path over the same provider. They must agree. They did not: the Messages usage
/// builder dropped thoughtsTokenCount while the streamed telemetry reached past it to
/// `UsageMetadata::counts()`, so the same response billed differently depending only on whether
/// the client streamed.
#[test]
fn msg_usage_agrees_across_buffered_streamed_and_completions() {
	let body = json!({
		"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] }, "finishReason": "STOP" }],
		"usageMetadata": {
			"promptTokenCount": 100,
			"candidatesTokenCount": 20,
			"totalTokenCount": 145,
			"thoughtsTokenCount": 25
		}
	});
	let bytes = gemini_response_bytes(body.clone());

	let buffered = to_messages::translate_response(&bytes)
		.expect("translate_response ok")
		.to_llm_response(crate::LogContentFields::default());
	let completions = to_completions::translate_response(&bytes)
		.expect("translate_response ok")
		.to_llm_response(crate::LogContentFields::default());

	let captured = passthrough::captured_info();
	let guard = crate::StreamingUsageGuard::new(Box::new(passthrough::Capture(captured.clone())));
	let mut state = to_messages::StreamState::new(crate::LogContentFields::default());
	let chunk: vg::GenerateContentResponse =
		serde_json::from_value(body).expect("valid gemini stream chunk");
	let events = state.translate(&chunk, &guard);
	let streamed = captured.lock().unwrap();

	assert_eq!(buffered.output_tokens, Some(45), "buffered log");
	assert_eq!(
		streamed.response.output_tokens, buffered.output_tokens,
		"streamed and buffered logs must agree"
	);
	assert_eq!(
		completions.output_tokens, buffered.output_tokens,
		"the Messages path must use the same output convention as completions"
	);
	assert_eq!(streamed.response.total_tokens, buffered.total_tokens);

	// The wire `message_delta.usage` a streaming client sees must match the buffered body too.
	let wire_output = events
		.iter()
		.find_map(|(_, ev)| match ev {
			crate::types::messages::typed::MessagesStreamEvent::MessageDelta { usage, .. } => {
				usage.output_tokens
			},
			_ => None,
		})
		.expect("message_delta carries usage");
	assert_eq!(wire_output, 45, "streamed wire output_tokens");
}

// ---------- Streaming: Messages (to_messages) ----------

/// Feed one Gemini stream chunk through the Messages stream state and return all emitted
/// events as JSON objects.
fn msg_stream_chunk(state: &mut to_messages::StreamState, v: Value) -> Vec<Value> {
	let chunk: vg::GenerateContentResponse =
		serde_json::from_value(v).expect("valid gemini stream chunk");
	let log = crate::StreamingUsageGuard::default();
	state
		.translate(&chunk, &log)
		.into_iter()
		.map(|(_, ev)| serde_json::to_value(ev).expect("serialize event"))
		.collect()
}

#[test]
fn msg_stream_text_emits_message_start_and_text_block() {
	let mut s = to_messages::StreamState::new(crate::LogContentFields::default());
	let events = msg_stream_chunk(
		&mut s,
		json!({ "candidates": [{
			"content": { "role": "model", "parts": [{ "text": "hello" }] },
			"finishReason": "STOP"
		}] }),
	);
	// message_start, content_block_start, content_block_delta, content_block_stop, message_delta
	assert_eq!(events[0]["type"], "message_start");
	assert_eq!(events[1]["type"], "content_block_start");
	assert_eq!(events[1]["content_block"]["type"], "text");
	assert_eq!(events[2]["type"], "content_block_delta");
	assert_eq!(events[2]["delta"]["type"], "text_delta");
	assert_eq!(events[2]["delta"]["text"], "hello");
	assert_eq!(events[3]["type"], "content_block_stop");
	assert_eq!(events[4]["type"], "message_delta");
	assert_eq!(events[4]["delta"]["stop_reason"], "end_turn");
}

#[test]
fn msg_stream_thinking_before_text() {
	let mut s = to_messages::StreamState::new(crate::LogContentFields::default());
	let events = msg_stream_chunk(
		&mut s,
		json!({ "candidates": [{
			"content": { "role": "model", "parts": [
				{ "text": "thought", "thought": true, "thoughtSignature": "SIG" },
				{ "text": "answer" }
			]},
			"finishReason": "STOP"
		}] }),
	);
	// thinking block: start, thinking_delta, signature_delta, stop
	assert_eq!(events[0]["type"], "message_start");
	assert_eq!(events[1]["type"], "content_block_start");
	assert_eq!(events[1]["content_block"]["type"], "thinking");
	assert_eq!(events[2]["type"], "content_block_delta");
	assert_eq!(events[2]["delta"]["type"], "thinking_delta");
	assert_eq!(events[2]["delta"]["thinking"], "thought");
	assert_eq!(events[3]["type"], "content_block_delta");
	assert_eq!(events[3]["delta"]["type"], "signature_delta");
	assert_eq!(events[3]["delta"]["signature"], "SIG");
	// thinking block close
	assert_eq!(events[4]["type"], "content_block_stop");
	assert_eq!(events[4]["index"], 0);
	// text block opens
	assert_eq!(events[5]["type"], "content_block_start");
	assert_eq!(events[5]["content_block"]["type"], "text");
	assert_eq!(events[5]["index"], 1);
}

#[test]
fn msg_stream_tool_call_block() {
	let mut s = to_messages::StreamState::new(crate::LogContentFields::default());
	let events = msg_stream_chunk(
		&mut s,
		json!({ "candidates": [{
			"content": { "role": "model", "parts": [
				{ "functionCall": { "name": "get_time", "args": { "tz": "UTC" } } }
			]},
			"finishReason": "STOP"
		}] }),
	);
	assert_eq!(events[0]["type"], "message_start");
	assert_eq!(events[1]["type"], "content_block_start");
	assert_eq!(events[1]["content_block"]["type"], "tool_use");
	assert_eq!(events[1]["content_block"]["name"], "get_time");
	assert_eq!(events[2]["type"], "content_block_delta");
	assert_eq!(events[2]["delta"]["type"], "input_json_delta");
	// args must be JSON
	let partial: Value =
		serde_json::from_str(events[2]["delta"]["partial_json"].as_str().unwrap()).unwrap();
	assert_eq!(partial["tz"], "UTC");
	assert_eq!(events[3]["type"], "content_block_stop");
	// stop_reason: tool_use (STOP + saw_tool_call)
	assert_eq!(events[4]["type"], "message_delta");
	assert_eq!(events[4]["delta"]["stop_reason"], "tool_use");
}

#[test]
fn msg_stream_text_continues_across_chunks() {
	let mut s = to_messages::StreamState::new(crate::LogContentFields::default());
	// First chunk: text part, no finishReason
	let e1 = msg_stream_chunk(
		&mut s,
		json!({ "candidates": [{
			"content": { "role": "model", "parts": [{ "text": "hel" }] }
		}] }),
	);
	// Second chunk: continuation, with finishReason
	let e2 = msg_stream_chunk(
		&mut s,
		json!({ "candidates": [{
			"content": { "role": "model", "parts": [{ "text": "lo" }] },
			"finishReason": "STOP"
		}] }),
	);
	// First chunk: message_start, block_start, delta (no finish)
	assert_eq!(e1[0]["type"], "message_start");
	assert_eq!(e1[1]["type"], "content_block_start");
	assert_eq!(e1[2]["type"], "content_block_delta");
	assert_eq!(e1[2]["delta"]["text"], "hel");
	assert_eq!(
		e1.len(),
		3,
		"no block_stop or message_delta without finishReason"
	);
	// Second chunk: delta into same block (no new block_start), block_stop, message_delta
	assert_eq!(e2[0]["type"], "content_block_delta");
	assert_eq!(e2[0]["delta"]["text"], "lo");
	assert_eq!(e2[0]["index"], 0, "same block index");
	assert_eq!(e2[1]["type"], "content_block_stop");
	assert_eq!(e2[2]["type"], "message_delta");
	assert_eq!(e2[3]["type"], "message_stop");
}

// ---------- Streaming: translate_stream wire-level tests ----------
/// Every other streaming translator records the gap between token-bearing chunks. This path
/// recorded only `first_token`, so the Messages stream reported no inter-token latency where
/// the completions stream over the same provider does.
#[test]
fn msg_stream_records_inter_chunk_latencies() {
	let captured = passthrough::captured_info();
	let guard = crate::StreamingUsageGuard::new(Box::new(passthrough::Capture(captured.clone())));
	let mut s = to_messages::StreamState::new(crate::LogContentFields::default());

	for text in ["one", "two", "three"] {
		let chunk: vg::GenerateContentResponse = serde_json::from_value(json!({
			"candidates": [{ "content": { "role": "model", "parts": [{ "text": text }] } }]
		}))
		.expect("valid gemini stream chunk");
		let _ = s.translate(&chunk, &guard);
	}

	let info = captured.lock().unwrap();
	assert!(info.response.first_token.is_some(), "first token recorded");
	assert!(
		!info.response.inter_chunk_latencies.is_empty(),
		"a gap is recorded for every token-bearing chunk after the first"
	);
}

// These drive `to_messages::translate_stream` end-to-end (real SSE bytes in, Anthropic
// SSE events out) to catch wiring bugs that state-machine unit tests cannot reach.

/// Collect all SSE events from a `translate_stream` Body into a Vec of deserialized
/// Values, one per `data:` line that parses as JSON.
async fn collect_stream_events(body: agent_http::Body) -> Vec<Value> {
	use http_body_util::BodyExt;
	let bytes = body.collect().await.unwrap().to_bytes();
	String::from_utf8(bytes.to_vec())
		.unwrap()
		.lines()
		.filter_map(|line| line.strip_prefix("data: "))
		.filter_map(|data| serde_json::from_str::<Value>(data).ok())
		.collect()
}

/// Build a one-chunk Gemini SSE stream followed by a clean close (no [DONE]).
fn gemini_sse(chunk: Value) -> agent_http::Body {
	let data = format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap());
	agent_http::Body::from(data)
}

#[tokio::test]
async fn translate_stream_emits_message_stop_on_clean_close() {
	let body = gemini_sse(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [{ "text": "hello" }] },
			"finishReason": "STOP"
		}]
	}));
	let log = crate::StreamingUsageGuard::default();
	let out = to_messages::translate_stream(
		body,
		1024 * 1024,
		strng::new("gemini-2.5-flash"),
		log,
		crate::LogContentFields::default(),
	);
	let events = collect_stream_events(out).await;

	let types: Vec<&str> = events.iter().filter_map(|e| e["type"].as_str()).collect();
	assert!(
		types.contains(&"message_start"),
		"expected message_start, got: {types:?}"
	);
	assert!(
		types.contains(&"message_delta"),
		"expected message_delta, got: {types:?}"
	);
	assert_eq!(
		types.last().copied(),
		Some("message_stop"),
		"last event must be message_stop; got: {types:?}"
	);
}

#[tokio::test]
async fn translate_stream_message_stop_on_truncated_stream_no_finish_reason() {
	// Gemini closes without ever sending a finishReason (truncated stream).
	// Client must still receive a well-terminated message (message_delta + message_stop).
	let body = gemini_sse(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [{ "text": "partial" }] }
			// no finishReason
		}]
	}));
	let log = crate::StreamingUsageGuard::default();
	let out = to_messages::translate_stream(
		body,
		1024 * 1024,
		strng::new("gemini-2.5-flash"),
		log,
		crate::LogContentFields::default(),
	);
	let events = collect_stream_events(out).await;

	let types: Vec<&str> = events.iter().filter_map(|e| e["type"].as_str()).collect();
	assert!(
		types.contains(&"message_delta"),
		"truncated stream must emit message_delta; got: {types:?}"
	);
	assert_eq!(
		types.last().copied(),
		Some("message_stop"),
		"truncated stream must end with message_stop; got: {types:?}"
	);
	let delta = events
		.iter()
		.find(|e| e["type"] == "message_delta")
		.unwrap();
	assert_eq!(delta["delta"]["stop_reason"], "end_turn");
}

#[tokio::test]
async fn translate_stream_input_tokens_forwarded_to_client() {
	// Gemini sends usageMetadata only on the final chunk (carrying finishReason).
	// The client's message_delta must reflect the real input token count, not 0.
	let body = agent_http::Body::from(format!(
		"data: {}\n\ndata: {}\n\n",
		serde_json::to_string(&json!({
			"candidates": [{ "content": { "role": "model", "parts": [{ "text": "hi" }] } }]
		}))
		.unwrap(),
		serde_json::to_string(&json!({
			"candidates": [{
				"content": { "role": "model", "parts": [{ "text": "" }] },
				"finishReason": "STOP"
			}],
			"usageMetadata": {
				"promptTokenCount": 100,
				"candidatesTokenCount": 5,
				"totalTokenCount": 105,
				"cachedContentTokenCount": 20
			}
		}))
		.unwrap()
	));
	let log = crate::StreamingUsageGuard::default();
	let out = to_messages::translate_stream(
		body,
		1024 * 1024,
		strng::new("gemini-2.5-flash"),
		log,
		crate::LogContentFields::default(),
	);
	let events = collect_stream_events(out).await;

	let delta = events
		.iter()
		.find(|e| e["type"] == "message_delta")
		.unwrap();
	// input_tokens = promptTokenCount(100) - cachedContentTokenCount(20) = 80
	assert_eq!(
		delta["usage"]["input_tokens"], 80,
		"input_tokens must be prompt - cached"
	);
	assert_eq!(delta["usage"]["output_tokens"], 5);
	assert_eq!(delta["usage"]["cache_read_input_tokens"], 20);
}

// ---------- Regression: Messages -> Gemini request shape ----------

#[test]
fn msg_tool_result_and_text_split_into_separate_contents() {
	// Gemini 3 rejects a functionResponse that has sibling parts, and Anthropic clients routinely
	// put a tool_result and a follow-up text block in the SAME user message. Collecting both into
	// one entry produced a hard 400 on gemini-3; the completions path cannot hit this because
	// OpenAI tool results arrive as their own `tool` message.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "user", "content": "Weather in Berlin?" },
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_1", "name": "get_weather",
					"input": { "location": "Berlin" } }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temp\":9}" },
				{ "type": "text", "text": "and in Paris?" }
			]}
		],
		"tools": [{
			"name": "get_weather",
			"input_schema": { "type": "object", "properties": { "location": { "type": "string" } } }
		}]
	}));

	let fn_entry = &g["contents"][2];
	assert_eq!(fn_entry["parts"].as_array().unwrap().len(), 1, "got: {g}");
	assert!(
		fn_entry["parts"][0]["functionResponse"].is_object(),
		"tool result must be alone in its entry, got: {g}"
	);
	assert_eq!(
		g["contents"][3]["parts"][0]["text"], "and in Paris?",
		"trailing text must become its own user entry, got: {g}"
	);
}

#[test]
fn msg_tool_result_with_image_is_rejected() {
	// Gemini's functionResponse has no `parts`, so an image in a tool_result cannot be carried.
	// Reject rather than drop it, matching conversion::responses: answering as if the model had
	// seen a screenshot it never received is worse than a clear failure.
	let err = from_messages::translate(
		&msg_req(json!({
			"model": "gemini-2.5-pro",
			"max_tokens": 1024,
			"messages": [
				{ "role": "user", "content": "Screenshot?" },
				{ "role": "assistant", "content": [
					{ "type": "tool_use", "id": "toolu_1", "name": "grab", "input": {} }
				]},
				{ "role": "user", "content": [
					{ "type": "tool_result", "tool_use_id": "toolu_1", "content": [
						{ "type": "text", "text": "captured" },
						{ "type": "image", "source": { "type": "base64", "media_type": "image/png",
							"data": "iVBORw0KGgo=" } }
					]}
				]}
			],
			"tools": [{ "name": "grab", "input_schema": { "type": "object" } }]
		})),
		None,
	);
	let err = err.expect_err("image tool_result must be rejected");
	// Load-bearing: classify_ai_request maps UnsupportedConversion to 400, InvalidResponse to 503.
	assert!(
		matches!(err, crate::AIError::UnsupportedConversion(_)),
		"bad client input must be a request error, got {err:?}"
	);
}

#[test]
fn msg_tool_result_tool_reference_becomes_tool_name_text() {
	// Claude Code's ToolSearch answers with `tool_reference` blocks. Gemini's functionResponse
	// carries text only, so the reference is sent as the tool name, as conversion::bedrock and the
	// Completions IR do.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "user", "content": "Find the Jira tool." },
			{ "role": "assistant", "content": [
				{ "type": "tool_use", "id": "toolu_1", "name": "ToolSearch",
					"input": { "query": "jira" } }
			]},
			{ "role": "user", "content": [
				{ "type": "tool_result", "tool_use_id": "toolu_1", "content": [
					{ "type": "tool_reference", "tool_name": "mcp__jira__get_issue" }
				]}
			]}
		],
		"tools": [{ "name": "ToolSearch", "input_schema": { "type": "object" } }]
	}));

	let fr = &g["contents"][2]["parts"][0]["functionResponse"];
	assert_eq!(fr["name"], "ToolSearch", "got: {g}");
	assert_eq!(
		fr["response"]["content"], "mcp__jira__get_issue",
		"got: {g}"
	);
}

#[test]
fn msg_empty_text_block_is_dropped() {
	// Vertex rejects an empty text parameter. Anthropic clients send `{"type":"text","text":""}`
	// as a placeholder; the assistant arm already guarded this, the user arm did not.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"messages": [
			{ "role": "user", "content": [
				{ "type": "text", "text": "" },
				{ "type": "text", "text": "real" }
			]}
		]
	}));

	let parts = g["contents"][0]["parts"].as_array().unwrap();
	assert_eq!(parts.len(), 1, "empty text must not be emitted, got: {g}");
	assert_eq!(parts[0]["text"], "real");
}

#[test]
fn msg_thinking_budget_leaves_room_for_the_answer() {
	// Gemini counts thought tokens against maxOutputTokens, so budget == maxOutputTokens leaves
	// nothing for the answer and comes back empty with MAX_TOKENS.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 4096,
		"thinking": { "type": "enabled", "budget_tokens": 4096 },
		"messages": [{ "role": "user", "content": "hi" }]
	}));
	let budget = g["generationConfig"]["thinkingConfig"]["thinkingBudget"]
		.as_i64()
		.expect("budget present");
	assert!(
		budget < 4096,
		"budget must stay under maxOutputTokens, got: {g}"
	);

	// Too small to think within at all: omit thinkingConfig rather than send an unusable budget.
	let g = to_gemini_msg(json!({
		"model": "gemini-2.5-pro",
		"max_tokens": 1024,
		"thinking": { "type": "enabled", "budget_tokens": 4096 },
		"messages": [{ "role": "user", "content": "hi" }]
	}));
	assert!(
		g["generationConfig"]["thinkingConfig"].is_null(),
		"got: {g}"
	);
}

#[test]
fn msg_effort_uses_the_shared_budget_table() {
	// xhigh/max used to collapse into high's 4096, so the same request got a 4x smaller budget
	// depending only on whether the client spoke Messages or Completions.
	let budget_for = |effort: &str| {
		to_gemini_msg(json!({
			"model": "gemini-2.5-pro",
			"max_tokens": 32000,
			"output_config": { "effort": effort },
			"messages": [{ "role": "user", "content": "hi" }]
		}))["generationConfig"]["thinkingConfig"]["thinkingBudget"]
			.as_i64()
			.expect("budget present")
	};
	assert_eq!(budget_for("high"), 4096);
	assert_eq!(budget_for("xhigh"), 8192);
	assert_eq!(budget_for("max"), 16384);
}

/// On Gemini 3 the budget becomes a coarse level. Effort and the equivalent explicit
/// `budget_tokens` must land on the same level: they resolve through one table, so an
/// `xhigh` request and a 8192-token request cannot disagree.
#[test]
fn msg_effort_and_budget_agree_on_thinking_level() {
	let level_for_effort = |effort: &str| {
		to_gemini_msg(json!({
			"model": "gemini-3-pro",
			"max_tokens": 32000,
			"output_config": { "effort": effort },
			"messages": [{ "role": "user", "content": "hi" }]
		}))["generationConfig"]["thinkingConfig"]["thinkingLevel"]
			.as_str()
			.expect("level present")
			.to_string()
	};
	let level_for_budget = |budget: i64| {
		to_gemini_msg(json!({
			"model": "gemini-3-pro",
			"max_tokens": 32000,
			"thinking": { "type": "enabled", "budget_tokens": budget },
			"messages": [{ "role": "user", "content": "hi" }]
		}))["generationConfig"]["thinkingConfig"]["thinkingLevel"]
			.as_str()
			.expect("level present")
			.to_string()
	};

	for (effort, budget, expected) in [
		("low", 1024, "low"),
		("medium", 2048, "medium"),
		("high", 4096, "high"),
		("xhigh", 8192, "high"),
		("max", 16384, "high"),
	] {
		assert_eq!(level_for_effort(effort), expected, "effort {effort}");
		assert_eq!(level_for_budget(budget), expected, "budget {budget}");
	}
	// A level request must never also carry a numeric budget.
	let g = to_gemini_msg(json!({
		"model": "gemini-3-pro",
		"max_tokens": 32000,
		"output_config": { "effort": "high" },
		"messages": [{ "role": "user", "content": "hi" }]
	}));
	assert!(
		g["generationConfig"]["thinkingConfig"]["thinkingBudget"].is_null(),
		"got: {g}"
	);
}

#[test]
fn msg_thinking_enabled_uses_thinking_level_on_gemini_4_and_budget_on_gemini_25() {
	let gemini_4 = to_gemini_msg(json!({
		"model": "google/gemini-4-argon",
		"max_tokens": 32000,
		"thinking": { "type": "enabled", "budget_tokens": 4096 },
		"messages": [{ "role": "user", "content": "hi" }]
	}));
	assert_eq!(
		gemini_4["generationConfig"]["thinkingConfig"]["thinkingLevel"], "high",
		"got: {gemini_4}"
	);
	assert!(
		gemini_4["generationConfig"]["thinkingConfig"]
			.get("thinkingBudget")
			.is_none(),
		"got: {gemini_4}"
	);

	let gemini_25 = to_gemini_msg(json!({
		"model": "google/gemini-2.5-pro",
		"max_tokens": 32000,
		"thinking": { "type": "enabled", "budget_tokens": 4096 },
		"messages": [{ "role": "user", "content": "hi" }]
	}));
	assert_eq!(
		gemini_25["generationConfig"]["thinkingConfig"]["thinkingBudget"], 4096,
		"got: {gemini_25}"
	);
	assert!(
		gemini_25["generationConfig"]["thinkingConfig"]
			.get("thinkingLevel")
			.is_none(),
		"got: {gemini_25}"
	);
}

#[test]
fn msg_resp_signed_thought_parts_become_separate_thinking_blocks() {
	// A thoughtSignature attests only the thought text it arrives with. Merging several signed
	// parts into one block kept just the last signature, so echoing the block back 400s.
	let r = msg_resp(json!({
		"candidates": [{
			"content": { "role": "model", "parts": [
				{ "text": "first thought", "thought": true, "thoughtSignature": "sig-a" },
				{ "text": "second thought", "thought": true, "thoughtSignature": "sig-b" },
				{ "text": "answer" }
			]},
			"finishReason": "STOP"
		}]
	}));

	let blocks = r["content"].as_array().unwrap();
	let thinking: Vec<_> = blocks.iter().filter(|b| b["type"] == "thinking").collect();
	assert_eq!(thinking.len(), 2, "one block per signature, got: {r}");
	assert_eq!(thinking[0]["thinking"], "first thought");
	assert_eq!(thinking[0]["signature"], "sig-a");
	assert_eq!(thinking[1]["thinking"], "second thought");
	assert_eq!(thinking[1]["signature"], "sig-b");
}

#[rstest::rstest]
#[case::snake_case("thinking_config", json!({ "thinkingBudget": 0 }))]
#[case::camel_case("thinkingConfig", json!({ "includeThoughts": true }))]
fn explicit_thinking_config_passes_through(#[case] field: &str, #[case] config: Value) {
	let mut body = json!({
		"model": "gemini-2.5-pro",
		"messages": [{ "role": "user", "content": "x" }],
		"reasoning_effort": "high"
	});
	body[field] = config.clone();
	let g = to_gemini(body);
	assert_eq!(g["generationConfig"]["thinkingConfig"], config);
}

#[test]
fn reply_without_candidates_or_block_stops() {
	let r = resp(json!({ "candidates": [], "modelVersion": "gemini-2.5-pro" }));
	assert_eq!(r["choices"][0]["finish_reason"], "stop");
	assert_eq!(r["choices"][0]["message"]["content"], "");
}
