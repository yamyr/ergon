use std::collections::HashSet;

use iced::{
    widget::{
        button, column, container, markdown, pick_list, row, scrollable, text, text_input, Row,
    },
    Alignment, Element,
    Length::{self, Fill, Shrink},
    Task, Theme,
};

use crate::{
    api::clients::get_model_manager,
    models::{Clients, CompletionResponse, Message, ModelInfo, Tool, ToolCall, ToolCallResult},
    ui::chat::{
        call_tool, complete_message, load_models, load_tools, models::ChatMessage, ChatAction,
    },
};

const ONBOARDING_STEPS: [&str; 4] = [
    "Welcome to Mars Ops. Start in the control panel to set voice pause and queue awareness.",
    "Use the model selector and Send to dispatch commands. Queue status tracks in-flight tool calls.",
    "Open the Mars map panel and click each active entity to inspect its mission role.",
    "You are ready. Keep the guide open for context or dismiss it when you are comfortable.",
];

const ACTIVE_ENTITIES: [(&str, &str, &str); 4] = [
    (
        "Habitat-01",
        "Nominal",
        "Primary life support hub. Tracks crew load, oxygen reserves, and thermal stability.",
    ),
    (
        "Rover-Astra",
        "Surveying",
        "Ground rover mapping mineral signatures and reporting route hazards.",
    ),
    (
        "Orbiter-Relay",
        "Linked",
        "Orbital relay managing long-range uplink and packet prioritization.",
    ),
    (
        "ISRU-Plant",
        "Producing",
        "In-situ resource unit generating fuel feedstock and water recovery metrics.",
    ),
];

#[derive(Debug, Default, Clone)]
pub struct State {
    messages: Vec<ChatMessage>,
    input_value: String,
    awaiting_response: bool,
    selected_model: Option<String>,
    available_models: Vec<ModelInfo>,
    available_tools: Vec<Tool>,
    pending_tool_calls: HashSet<String>,
    voice_paused: bool,
    show_onboarding: bool,
    onboarding_step: usize,
    selected_entity: usize,
}

impl State {
    pub fn new() -> (Self, Task<ChatAction>) {
        let state = State {
            awaiting_response: true,
            show_onboarding: true,
            ..Default::default()
        };
        let task = Task::batch([
            Task::perform(load_models(), ChatAction::ModelsLoaded),
            Task::perform(load_tools(), ChatAction::ToolsLoaded),
        ]);
        (state, task)
    }

    pub fn update(&mut self, action: ChatAction) -> Task<ChatAction> {
        match action {
            ChatAction::InputChanged(value) => self.on_input_changed(value),
            ChatAction::SendMessage => self.on_send_message(),
            ChatAction::ResponseReceived(response) => self.on_response_received(response),
            ChatAction::ModelSelected(model_name) => self.on_model_selected(model_name),
            ChatAction::ModelsLoaded(models) => self.on_models_loaded(models),
            ChatAction::UrlClicked(url) => self.on_url_clicked(url),
            ChatAction::ToolsLoaded(tools) => self.on_tools_loaded(tools),
            ChatAction::CallTool(tool_call) => self.on_tool_called(tool_call),
            ChatAction::ToolResponseReceived(response) => self.on_tool_response_received(response),
            ChatAction::ToggleVoicePause => self.on_toggle_voice_pause(),
            ChatAction::ResetVoicePause => self.on_reset_voice_pause(),
            ChatAction::NextOnboardingStep => self.on_next_onboarding_step(),
            ChatAction::DismissOnboarding => self.on_dismiss_onboarding(),
            ChatAction::SelectActiveEntity(index) => self.on_select_active_entity(index),
        }
    }

    fn on_input_changed(&mut self, value: String) -> Task<ChatAction> {
        self.input_value = value;
        Task::none()
    }

    fn on_send_message(&mut self) -> Task<ChatAction> {
        self.awaiting_response = true;
        if !self.input_value.is_empty() {
            let user_message = self.build_pending_message();
            self.messages.push(user_message);
        }

        let default_model = "gpt-4o-mini".to_string();
        let model_name = self.selected_model.as_ref().unwrap_or(&default_model);
        let model = get_model_manager()
            .find_model(model_name)
            .unwrap_or(None)
            .unwrap_or(ModelInfo {
                name: "gpt-4o-mini".to_string(),
                id: "gpt-4o-mini".to_string(),
                client: Clients::OpenAI,
            });
        Task::perform(
            complete_message(
                self.messages.clone(),
                model.client.clone(),
                model.id.clone(),
                self.available_tools.clone(),
            ),
            ChatAction::ResponseReceived,
        )
    }

    fn build_pending_message(&self) -> ChatMessage {
        ChatMessage {
            message: Message::user(self.input_value.clone()),
            markdown_items: markdown::parse(&self.input_value).collect(),
        }
    }

    fn on_response_received(&mut self, response: CompletionResponse) -> Task<ChatAction> {
        let choices = &response.choices;
        self.input_value.clear();
        if choices.is_empty() {
            self.messages
                .push(Message::assistant("Error: No response from model.".to_string()).into());
            self.awaiting_response = false;
            return Task::none();
        }
        self.messages.append(
            choices[0]
                .message
                .iter()
                .map(|m| m.clone().into())
                .collect::<Vec<_>>()
                .as_mut(),
        );
        let tool_calls = self.get_response_tool_calls(choices);
        if !tool_calls.is_empty() {
            tool_calls.iter().for_each(|tool_call| {
                self.pending_tool_calls.insert(tool_call.id.clone());
            });
            Task::batch(
                tool_calls
                    .into_iter()
                    .map(|tool_call| Task::perform(async move { tool_call }, ChatAction::CallTool)),
            )
        } else {
            self.awaiting_response = false;
            Task::none()
        }
    }

    fn get_response_tool_calls(&self, choices: &[crate::models::Choice]) -> Vec<ToolCall> {
        if !choices.is_empty() {
            choices[0]
                .message
                .iter()
                .flat_map(|m| m.tool_calls.clone().unwrap_or(vec![]))
                .collect::<Vec<_>>()
        } else {
            vec![]
        }
    }

    fn on_model_selected(&mut self, model_name: String) -> Task<ChatAction> {
        self.selected_model = Some(model_name);
        Task::none()
    }

    fn on_models_loaded(&mut self, models: Vec<ModelInfo>) -> Task<ChatAction> {
        self.available_models = models;
        if self.selected_model.is_none() && !self.available_models.is_empty() {
            self.selected_model = Some(self.available_models[0].name.clone());
        }
        self.awaiting_response = false;
        Task::none()
    }

    fn on_tools_loaded(&mut self, tools: Vec<crate::models::Tool>) -> Task<ChatAction> {
        self.available_tools = tools;
        Task::none()
    }

    fn on_tool_called(&mut self, tool_call: ToolCall) -> Task<ChatAction> {
        Task::perform(call_tool(tool_call), ChatAction::ToolResponseReceived)
    }

    fn on_tool_response_received(
        &mut self,
        response: Result<ToolCallResult, (String, String)>,
    ) -> Task<ChatAction> {
        match response {
            Ok(result) => {
                self.pending_tool_calls.remove(&result.id);
                let message: Message = result.into();
                self.messages.push(message.into())
            }
            Err((call_id, error_message)) => {
                log::error!("Tool call failed: {}", error_message);
                self.pending_tool_calls.remove(&call_id);
                self.messages
                    .push(Message::tool_result(call_id, error_message, Some(true)).into())
            }
        }
        if self.pending_tool_calls.is_empty() {
            self.on_send_message()
        } else {
            Task::none()
        }
    }

    fn on_url_clicked(&mut self, url: String) -> Task<ChatAction> {
        log::info!("URL clicked: {}", url);
        Task::none()
    }

    fn on_toggle_voice_pause(&mut self) -> Task<ChatAction> {
        self.voice_paused = !self.voice_paused;
        Task::none()
    }

    fn on_reset_voice_pause(&mut self) -> Task<ChatAction> {
        self.voice_paused = false;
        Task::none()
    }

    fn on_next_onboarding_step(&mut self) -> Task<ChatAction> {
        if self.onboarding_step + 1 < ONBOARDING_STEPS.len() {
            self.onboarding_step += 1;
        }
        Task::none()
    }

    fn on_dismiss_onboarding(&mut self) -> Task<ChatAction> {
        self.show_onboarding = false;
        Task::none()
    }

    fn on_select_active_entity(&mut self, index: usize) -> Task<ChatAction> {
        if index < ACTIVE_ENTITIES.len() {
            self.selected_entity = index;
            if self.onboarding_step < 3 {
                self.onboarding_step = 3;
            }
        }
        Task::none()
    }

    pub fn view<'a>(&'a self, theme: &'a Theme) -> Element<'a, ChatAction> {
        let mut chat_window = column![self.build_control_panel(), self.build_input_area(),]
            .spacing(10)
            .padding(10);

        if self.show_onboarding {
            chat_window = chat_window.push(self.build_onboarding_guide());
        }

        chat_window = chat_window
            .push(self.build_entity_map_panel())
            .push(self.build_message_list(theme));

        container(chat_window)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn build_message_list<'a>(&'a self, theme: &'a Theme) -> Element<'a, ChatAction> {
        let rows: Vec<Element<ChatAction>> = self
            .messages
            .iter()
            .map(|msg| Self::build_message_row(&msg.message.role, msg, theme))
            .collect();

        scrollable(
            container(column(rows).spacing(10).padding(10))
                .width(Length::Fill)
                .padding(10),
        )
        .height(Length::Fill)
        .into()
    }

    fn build_message_row<'a>(
        role: &'a str,
        message: &'a ChatMessage,
        theme: &'a Theme,
    ) -> Element<'a, ChatAction> {
        let align = match role {
            "user" => Alignment::End,
            _ => Alignment::Start,
        };
        let color = match role {
            "user" => theme.palette().primary,
            "assistant" => theme.palette().text,
            _ => theme.palette().background,
        };
        let role_widget: container::Container<'_, ChatAction, _, _> =
            container(text(role).color(color))
                .width(Shrink)
                .align_x(align);
        let content_widget: container::Container<'_, ChatAction, _, _> = container(
            markdown(
                &message.markdown_items,
                markdown::Settings::with_style(markdown::Style::from_palette(theme.palette())),
            )
            .map(|url| ChatAction::UrlClicked(url.to_string())),
        )
        .width(Fill)
        .align_x(align);
        let mut elements = vec![];
        match role {
            "user" => {
                elements.push(content_widget.into());
                elements.push(role_widget.into());
            }
            "assistant" | "tool" => {
                elements.push(role_widget.into());
                elements.push(content_widget.into());
            }
            _ => {}
        }

        Row::from_vec(elements).spacing(20).width(Fill).into()
    }

    fn build_input_area(&self) -> Element<'_, ChatAction> {
        let input = if self.awaiting_response {
            text_input("Type a message...", &self.input_value)
                .on_input_maybe(None::<fn(String) -> ChatAction>)
                .width(Length::FillPortion(8))
        } else {
            text_input("Type a message...", &self.input_value)
                .on_input(ChatAction::InputChanged)
                .on_submit(ChatAction::SendMessage)
                .width(Length::FillPortion(8))
        };

        row![
            input,
            button("Send")
                .on_press_maybe(if self.awaiting_response {
                    None
                } else {
                    Some(ChatAction::SendMessage)
                })
                .width(Length::FillPortion(1)),
            pick_list(
                self.available_models
                    .iter()
                    .map(|m| m.name.clone())
                    .collect::<Vec<_>>(),
                self.selected_model.as_ref(),
                ChatAction::ModelSelected
            )
            .width(Length::FillPortion(3)),
        ]
        .spacing(10)
        .align_y(Alignment::Center)
        .into()
    }

    fn build_control_panel(&self) -> Element<'_, ChatAction> {
        let voice_state = if self.voice_paused {
            "Paused"
        } else {
            "Active"
        };
        let queue_count = self.pending_tool_calls.len();

        container(
            column![
                text("Mars Control Panel").size(20),
                row![
                    button(text(format!("Voice State: {}", voice_state)))
                        .on_press(ChatAction::ToggleVoicePause),
                    button("Reset Voice Pause").on_press(ChatAction::ResetVoicePause),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                row![
                    text(format!("User Queue: {} active tool call(s)", queue_count)),
                    text(if self.awaiting_response {
                        "Assistant status: Processing"
                    } else {
                        "Assistant status: Ready"
                    }),
                ]
                .spacing(15)
                .align_y(Alignment::Center),
                text(
                    "Tip: Use PAUSE Voice during review-heavy moments, then reset to resume live narration.",
                ),
            ]
            .spacing(8),
        )
        .width(Fill)
        .padding(12)
        .into()
    }

    fn build_onboarding_guide(&self) -> Element<'_, ChatAction> {
        let step_index = self.onboarding_step.min(ONBOARDING_STEPS.len() - 1);
        let at_last_step = step_index + 1 >= ONBOARDING_STEPS.len();

        container(
            column![
                text("Mars Mission Onboarding").size(20),
                text(format!(
                    "Step {}/{}",
                    step_index + 1,
                    ONBOARDING_STEPS.len()
                )),
                text(ONBOARDING_STEPS[step_index]),
                row![
                    button(if at_last_step {
                        "Guide Complete"
                    } else {
                        "Next Guide Step"
                    })
                    .on_press_maybe(if at_last_step {
                        None
                    } else {
                        Some(ChatAction::NextOnboardingStep)
                    }),
                    button("Dismiss Guide").on_press(ChatAction::DismissOnboarding),
                ]
                .spacing(10),
                text(
                    "Tooltip cue: Active entities on the map are clickable and reveal world-state context.",
                ),
            ]
            .spacing(8),
        )
        .width(Fill)
        .padding(12)
        .into()
    }

    fn build_entity_map_panel(&self) -> Element<'_, ChatAction> {
        let mut entity_buttons = row![].spacing(8).align_y(Alignment::Center);

        for (index, entity) in ACTIVE_ENTITIES.iter().enumerate() {
            let label = if index == self.selected_entity {
                format!("> {}", entity.0)
            } else {
                entity.0.to_string()
            };
            entity_buttons = entity_buttons
                .push(button(text(label)).on_press(ChatAction::SelectActiveEntity(index)));
        }

        let selected = ACTIVE_ENTITIES[self.selected_entity];

        container(
            column![
                text("Mars World Map: Active Entities").size(20),
                entity_buttons,
                text(format!("Selected: {}", selected.0)),
                text(format!("Status: {}", selected.1)),
                text(format!("Intel: {}", selected.2)),
                text(
                    "Guide hint: Click each entity to build a complete understanding of what is happening in the world.",
                ),
            ]
            .spacing(8),
        )
        .width(Fill)
        .padding(12)
        .into()
    }
}

#[cfg(test)]
mod tests {

    use crate::models::CompletionResponse;

    use super::*;
    use anyhow::Result;
    use iced::futures::executor::block_on;

    #[test]
    fn test_input_changed() {
        let mut state = State::default();

        let message = ChatAction::InputChanged("Hello, world!".to_string());
        let _ = state.update(message);

        assert_eq!(state.input_value, "Hello, world!");
    }

    async fn mock_complete_message(_messages: Vec<ChatMessage>) -> Result<String, String> {
        Ok("Mocked response".to_string())
    }

    #[test]
    fn test_send_message() {
        let mut state = State {
            input_value: "This is a test".to_string(),
            messages: vec![],
            selected_model: Some("gpt-4o-mini".to_string()),
            available_models: vec![ModelInfo {
                name: "gpt-4o-mini".to_string(),
                id: "gpt-4o-mini".to_string(),
                client: Clients::OpenAI,
            }],
            available_tools: vec![],
            awaiting_response: false,
            pending_tool_calls: HashSet::new(),
            voice_paused: false,
            show_onboarding: true,
            onboarding_step: 0,
            selected_entity: 0,
        };

        let message = ChatAction::SendMessage;
        let _ = state.update(message);
        assert!(state.awaiting_response);
        let result_action = block_on(async { mock_complete_message(state.messages.clone()).await });

        assert_eq!(state.messages.len(), 1);

        assert_eq!(state.messages[0].message.role, "user");
        assert_eq!(
            state.messages[0].message.text_content().first(),
            Some(&&"This is a test".to_string())
        );

        assert!(result_action.is_ok());
    }

    async fn mock_failt_complete_message() -> Result<String, String> {
        Err("Mocked bot response".to_string())
    }

    #[test]
    fn test_send_message_error() {
        let mut state = State {
            input_value: "This is a test".to_string(),
            messages: vec![],
            selected_model: Some("gpt-4o-mini".to_string()),
            available_models: vec![ModelInfo {
                name: "gpt-4o-mini".to_string(),
                id: "gpt-4o-mini".to_string(),
                client: Clients::OpenAI,
            }],
            available_tools: vec![],
            awaiting_response: false,
            pending_tool_calls: HashSet::new(),
            voice_paused: false,
            show_onboarding: true,
            onboarding_step: 0,
            selected_entity: 0,
        };

        let message = ChatAction::SendMessage;
        let _ = state.update(message);
        assert!(state.awaiting_response);
        let result_action = block_on(async { mock_failt_complete_message().await });

        assert_eq!(state.messages.len(), 1);

        assert_eq!(state.messages[0].message.role, "user");
        assert_eq!(
            state.messages[0].message.text_content().first(),
            Some(&&"This is a test".to_string())
        );

        assert!(result_action.is_err());
    }

    #[test]
    fn test_send_empty_message() {
        let mut state = State::default();

        let message = ChatAction::SendMessage;
        let _ = state.update(message);

        assert!(state.messages.is_empty());
    }

    #[test]
    fn test_response_received() {
        let mut state = State {
            input_value: "Hello".to_string(),
            messages: vec![ChatMessage {
                message: Message::user("Hello".to_string()),
                markdown_items: markdown::parse("Hello").collect(),
            }],
            selected_model: Some("gpt-4o-mini".to_string()),
            available_models: vec![ModelInfo {
                name: "gpt-4o-mini".to_string(),
                id: "gpt-4o-mini".to_string(),
                client: Clients::OpenAI,
            }],
            available_tools: vec![],
            awaiting_response: true,
            pending_tool_calls: HashSet::new(),
            voice_paused: false,
            show_onboarding: true,
            onboarding_step: 0,
            selected_entity: 0,
        };

        let response = ChatAction::ResponseReceived(CompletionResponse {
            id: "resp1".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4o-mini".to_string(),
            choices: vec![crate::models::Choice {
                index: 0,
                message: vec![crate::models::Message::assistant("Hi there!".to_string())],
                finish_reason: "stop".to_string(),
            }],
        });
        let _ = state.update(response);

        assert_eq!(state.messages.len(), 2);
        assert_eq!(state.messages[1].message.role, "assistant");
        assert_eq!(
            state.messages[1].message.text_content().first(),
            Some(&&"Hi there!".to_string())
        );
        assert!(state.input_value.is_empty());
        assert!(!state.awaiting_response);
    }

    #[test]
    fn test_response_received_error() {
        let mut state = State {
            input_value: "Hello".to_string(),
            messages: vec![ChatMessage {
                message: Message::user("Hello".to_string()),
                markdown_items: markdown::parse("Hello").collect(),
            }],
            selected_model: Some("gpt-4o-mini".to_string()),
            available_models: vec![ModelInfo {
                name: "gpt-4o-mini".to_string(),
                id: "gpt-4o-mini".to_string(),
                client: Clients::OpenAI,
            }],
            available_tools: vec![],
            awaiting_response: true,
            pending_tool_calls: HashSet::new(),
            voice_paused: false,
            show_onboarding: true,
            onboarding_step: 0,
            selected_entity: 0,
        };

        let response = ChatAction::ResponseReceived(CompletionResponse {
            id: "error".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4o-mini".to_string(),
            choices: vec![],
        });
        let _ = state.update(response);

        assert_eq!(state.messages.len(), 2);
        assert_eq!(state.messages[1].message.role, "assistant");
        assert_eq!(
            state.messages[1].message.text_content().first(),
            Some(&&"Error: No response from model.".to_string())
        );
        assert!(state.input_value.is_empty());
        assert!(!state.awaiting_response);
    }

    #[test]
    fn test_model_selection() {
        let mut state = State::default();
        let model_name = "gpt-4o-mini".to_string();

        let action = ChatAction::ModelSelected(model_name.clone());
        let _ = state.update(action);

        assert_eq!(state.selected_model, Some(model_name));
    }

    #[test]
    fn test_voice_pause_toggle_and_reset() {
        let mut state = State::default();

        let _ = state.update(ChatAction::ToggleVoicePause);
        assert!(state.voice_paused);

        let _ = state.update(ChatAction::ResetVoicePause);
        assert!(!state.voice_paused);
    }

    #[test]
    fn test_onboarding_step_advances() {
        let mut state = State::default();

        let _ = state.update(ChatAction::NextOnboardingStep);
        assert_eq!(state.onboarding_step, 1);
    }

    #[test]
    fn test_select_entity_updates_selection() {
        let mut state = State::default();

        let _ = state.update(ChatAction::SelectActiveEntity(2));
        assert_eq!(state.selected_entity, 2);
        assert_eq!(state.onboarding_step, 3);
    }

    #[test]
    fn test_select_entity_out_of_bounds_is_noop() {
        let mut state = State {
            selected_entity: 1,
            onboarding_step: 1,
            ..Default::default()
        };

        let _ = state.update(ChatAction::SelectActiveEntity(99));
        assert_eq!(state.selected_entity, 1);
        assert_eq!(state.onboarding_step, 1);
    }

    #[test]
    fn test_new_state_shows_onboarding() {
        let (state, _) = State::new();
        assert!(state.show_onboarding);
    }
}
