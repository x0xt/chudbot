use super::*;

pub(super) enum RuntimeTool<P, S, M, L, I, V, A>
where
    L: LlmProviderRegistry,
    I: ImageGeneratorRegistry,
    V: VideoGeneratorRegistry,
    A: AudioTranscriberRegistry,
{
    Fetch {
        name: ToolName,
        tool: FetchMessagesTool<P, S>,
    },
    Status {
        name: ToolName,
        tool: PostStatusTool<P, S>,
    },
    Reaction {
        name: ToolName,
        tool: AddReactionTool<P>,
    },
    UsageReport {
        name: ToolName,
        tool: UsageReportTool<S>,
    },
    Image {
        name: ToolName,
        tool: ImageGeneratorTool<RoutedImageGenerator<I>, M>,
    },
    Video {
        name: ToolName,
        tool: PersistentVideoGeneratorTool<RoutedVideoGenerator<V>, M, S>,
    },
    Audio {
        name: ToolName,
        tool: AudioTranscriptionTool<RoutedAudioTranscriber<A>, M>,
    },
    Asset {
        name: ToolName,
        tool: MediaAccessTool<M>,
    },
    Memory {
        name: ToolName,
        tool: memory::MemoryClientTool<S>,
    },
    Subagent {
        name: ToolName,
        tool: Subagent<RoutedLlmBackend<L>>,
    },
}

impl<P, S, M, L, I, V, A> RuntimeTool<P, S, M, L, I, V, A>
where
    P: MessagePlatformRegistry + Clone + 'static,
    S: BotStorage + Clone + 'static,
    M: MediaStore + Clone + 'static,
    L: LlmProviderRegistry + Clone + 'static,
    I: ImageGeneratorRegistry + Clone + 'static,
    V: VideoGeneratorRegistry + Clone + 'static,
    A: AudioTranscriberRegistry + Clone + 'static,
{
    pub(super) fn start(self, spec: AgentSpec) -> AgentBuilder {
        match self {
            Self::Fetch { name, tool } => spec.with_tool(name, tool),
            Self::Status { name, tool } => spec.with_tool(name, tool),
            Self::Reaction { name, tool } => spec.with_tool(name, tool),
            Self::UsageReport { name, tool } => spec.with_tool(name, tool),
            Self::Image { name, tool } => spec.with_tool(name, tool),
            Self::Video { name, tool } => spec.with_tool(name, tool),
            Self::Audio { name, tool } => spec.with_tool(name, tool),
            Self::Asset { name, tool } => spec.with_tool(name, tool),
            Self::Memory { name, tool } => spec.with_tool(name, tool),
            Self::Subagent { name, tool } => spec.with_tool(name, tool),
        }
    }

    pub(super) fn append(self, builder: AgentBuilder) -> AgentBuilder {
        match self {
            Self::Fetch { name, tool } => builder.with_tool(name, tool),
            Self::Status { name, tool } => builder.with_tool(name, tool),
            Self::Reaction { name, tool } => builder.with_tool(name, tool),
            Self::UsageReport { name, tool } => builder.with_tool(name, tool),
            Self::Image { name, tool } => builder.with_tool(name, tool),
            Self::Video { name, tool } => builder.with_tool(name, tool),
            Self::Audio { name, tool } => builder.with_tool(name, tool),
            Self::Asset { name, tool } => builder.with_tool(name, tool),
            Self::Memory { name, tool } => builder.with_tool(name, tool),
            Self::Subagent { name, tool } => builder.with_tool(name, tool),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct MediaAccessTool<M> {
    media_store: M,
    kind: MediaAccessKind,
}

impl<M> MediaAccessTool<M> {
    pub(super) fn new(media_store: M, kind: MediaAccessKind) -> Self {
        Self { media_store, kind }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum MediaAccessKind {
    Read,
    Stat,
    PublicUrl,
    Attach,
}

impl MediaAccessKind {
    fn description(self) -> &'static str {
        match self {
            Self::Read => {
                "Read a stored Chudbot image asset by file:// URI. Only verified image assets already in media storage are accepted; videos, audio, PDFs, unknown MIME types, and arbitrary filesystem paths are rejected. The tool returns metadata and makes the image visible to the next model step, but never returns raw bytes."
            }
            Self::Stat => {
                "Validate a stored Chudbot media URI and return whether it exists with MIME type and size metadata. This only checks media storage; it does not read or return file bytes."
            }
            Self::PublicUrl => {
                "Resolve a supported stored Chudbot media URI to its configured public URL when one is available. Images, videos, audio, and avatars are supported; unknown/non-media MIME types are rejected. This only returns metadata and a URL; it does not read or return file bytes."
            }
            Self::Attach => {
                "Attach an existing stored Chudbot image asset to the final platform reply. Only verified image assets already in media storage are accepted; videos, audio, PDFs, unknown MIME types, public URLs, and arbitrary filesystem paths are rejected. The tool queues the image for final delivery and never returns raw bytes."
            }
        }
    }
}

impl<M> ClientTool for MediaAccessTool<M>
where
    M: MediaStore,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: self.kind.description().to_string(),
            input_schema: asset_uri_tool_schema(),
        }
    }

    #[tracing::instrument(
        name = "tool.media_access",
        skip_all,
        fields(tool_call = %call.id, kind = ?self.kind)
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let uri = media_uri_from_tool_input(&call.input)?;
        match self.kind {
            MediaAccessKind::Read => self.read(uri).await,
            MediaAccessKind::Stat => Ok(self.stat(uri).await),
            MediaAccessKind::PublicUrl => Ok(self.public_url(uri).await),
            MediaAccessKind::Attach => self.attach(uri).await,
        }
    }
}

impl<M> MediaAccessTool<M>
where
    M: MediaStore,
{
    async fn read(&self, uri: MediaUri) -> Result<ClientToolOutput, BotToolError> {
        let media = self
            .media_store
            .media_from_uri(&uri)
            .await
            .map_err(|error| BotToolError::Media(error.to_string()))?;
        if !model_transcript_supports_media(media.as_ref()) {
            tracing::warn!(
                uri = %media.uri(),
                category = ?media.category(),
                mime_type = %media.mime_type(),
                "read rejected unsupported media asset"
            );
            return Err(BotToolError::InvalidInput(format!(
                "`read` only supports stored image assets with supported image MIME types; `{}` resolved as category `{:?}` with MIME type `{}`",
                media.uri(),
                media.category(),
                media.mime_type()
            )));
        }

        let value = media_access_metadata_json(
            media.as_ref(),
            serde_json::json!({
                "exists": true,
                "visible_to_model": true,
                "content": {
                    "kind": "image",
                    "delivery": "attached_to_next_model_step",
                    "bytes_returned": false
                }
            }),
        );
        tracing::info!(
            uri = %media.uri(),
            mime_type = %media.mime_type(),
            size_bytes = media.size_bytes(),
            "read exposed stored image asset to model"
        );
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: vec![media],
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }

    async fn attach(&self, uri: MediaUri) -> Result<ClientToolOutput, BotToolError> {
        let media = self
            .media_store
            .media_from_uri(&uri)
            .await
            .map_err(|error| BotToolError::Media(error.to_string()))?;
        if !attach_supports_media(media.as_ref()) {
            tracing::warn!(
                uri = %media.uri(),
                category = ?media.category(),
                mime_type = %media.mime_type(),
                "attach rejected unsupported media asset"
            );
            return Err(BotToolError::InvalidInput(format!(
                "`attach` only supports stored image assets; `{}` resolved as category `{:?}` with MIME type `{}`",
                media.uri(),
                media.category(),
                media.mime_type()
            )));
        }

        let value = media_access_metadata_json(
            media.as_ref(),
            serde_json::json!({
                "exists": true,
                "attached": true,
                "delivery": {
                    "platform_reply": "The image will be attached to the final platform reply automatically. Do not paste media URIs, filenames, public URLs, or markdown image links in user-facing text.",
                    "deduplication": "If this URI is already queued by generated media or another attach call, it will only be sent once."
                }
            }),
        );
        tracing::info!(
            uri = %media.uri(),
            mime_type = %media.mime_type(),
            size_bytes = media.size_bytes(),
            "queued stored image asset for final reply attachment"
        );
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }

    async fn stat(&self, uri: MediaUri) -> ClientToolOutput {
        let value = match self.media_store.media_from_uri(&uri).await {
            Ok(media) => media_access_metadata_json(
                media.as_ref(),
                serde_json::json!({
                    "exists": true,
                }),
            ),
            Err(error) => serde_json::json!({
                "uri": uri.as_str(),
                "exists": false,
                "error": error.to_string(),
            }),
        };
        ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        }
    }

    async fn public_url(&self, uri: MediaUri) -> ClientToolOutput {
        let value = match self.media_store.media_from_uri(&uri).await {
            Ok(media) if !public_url_supports_media(media.as_ref()) => media_access_metadata_json(
                media.as_ref(),
                serde_json::json!({
                    "exists": true,
                    "available": false,
                    "public_url": null,
                    "error": "unsupported media type for public_url",
                }),
            ),
            Ok(media) => match media.public_url().await {
                Ok(public_url) => media_access_metadata_json(
                    media.as_ref(),
                    serde_json::json!({
                        "exists": true,
                        "available": true,
                        "public_url": public_url.as_str(),
                    }),
                ),
                Err(error) => media_access_metadata_json(
                    media.as_ref(),
                    serde_json::json!({
                        "exists": true,
                        "available": false,
                        "public_url": null,
                        "error": error.to_string(),
                    }),
                ),
            },
            Err(error) => serde_json::json!({
                "uri": uri.as_str(),
                "exists": false,
                "available": false,
                "public_url": null,
                "error": error.to_string(),
            }),
        };
        ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct AudioTranscriptionTool<T, M> {
    transcriber: T,
    media_store: M,
    default_keyterms: Vec<String>,
    description: String,
}

impl<T, M> AudioTranscriptionTool<T, M> {
    pub(super) fn new(transcriber: T, media_store: M) -> Self {
        Self {
            transcriber,
            media_store,
            default_keyterms: Vec::new(),
            description: "Transcribe a stored audio attachment and return its speech as text."
                .to_string(),
        }
    }

    pub(super) fn with_default_keyterms(mut self, keyterms: Vec<String>) -> Self {
        self.default_keyterms = keyterms;
        self
    }

    pub(super) fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }
}

impl<T, M> ClientTool for AudioTranscriptionTool<T, M>
where
    T: AudioTranscriber,
    M: MediaStore,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: self.description.clone(),
            input_schema: audio_transcription_tool_schema(),
        }
    }

    #[tracing::instrument(
        name = "tool.transcribe_audio",
        skip_all,
        fields(tool_call = %call.id)
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let mut request =
            audio_transcription_request_from_tool_input(&self.media_store, call.input).await?;
        append_default_audio_keyterms(&mut request.keyterms, &self.default_keyterms);
        let audio_uri = request.audio.uri().to_string();
        let audio_mime_type = request.audio.mime_type().to_string();
        let audio_size_bytes = request.audio.size_bytes();
        tracing::debug!(
            audio_uri = %audio_uri,
            audio_mime_type = %audio_mime_type,
            audio_size_bytes,
            language = ?request.language.as_deref(),
            keyterms = request.keyterms.len(),
            model = ?request.model.as_ref().map(ModelId::as_str),
            "parsed audio transcription request"
        );
        let transcription = self
            .transcriber
            .transcribe_audio(request)
            .await
            .map_err(|error| {
                tracing::warn!(error = %error, "audio transcription failed");
                BotToolError::Generator(error.to_string())
            })?;
        let result = audio_transcription_model_result_json(&transcription);
        let trace_response = serde_json::json!({
            "audio": {
                "uri": audio_uri,
                "mime_type": audio_mime_type,
                "size_bytes": audio_size_bytes,
            },
            "transcription": result,
        });
        tracing::info!(
            duration_seconds = transcription.duration_seconds,
            text_chars = transcription.text.chars().count(),
            usage_records = transcription.usage.len(),
            "audio transcription tool completed"
        );

        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: result.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response,
            usage: transcription.usage,
        })
    }
}

pub(super) trait PersistentVideoStorage: Clone + Send + Sync {
    type Error: std::error::Error + Send + Sync + 'static;

    fn create_video_job(
        &self,
        input: CreateVideoJob,
    ) -> impl Future<Output = Result<StoredVideoJob, Self::Error>> + Send;

    fn update_video_job(
        &self,
        input: UpdateVideoJob,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send;

    fn count_active_video_generations(
        &self,
        input: CountActiveVideoGenerations,
    ) -> impl Future<Output = Result<u64, Self::Error>> + Send;
}

impl<T> PersistentVideoStorage for T
where
    T: BotStorage + Clone + Send + Sync,
{
    type Error = T::Error;

    fn create_video_job(
        &self,
        input: CreateVideoJob,
    ) -> impl Future<Output = Result<StoredVideoJob, Self::Error>> + Send {
        BotStorage::create_video_job(self, input)
    }

    fn update_video_job(
        &self,
        input: UpdateVideoJob,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send {
        BotStorage::update_video_job(self, input)
    }

    fn count_active_video_generations(
        &self,
        input: CountActiveVideoGenerations,
    ) -> impl Future<Output = Result<u64, Self::Error>> + Send {
        BotStorage::count_active_video_generations(self, input)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct VideoRateLimitLockKey {
    platform: PlatformName,
    scope_id: Option<ExternalId>,
}

impl VideoRateLimitLockKey {
    fn from_user(user: &UserRef) -> Self {
        Self {
            platform: user.platform.clone(),
            scope_id: user.guild_id.clone(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct VideoRateLimitLocks {
    inner: Arc<Mutex<BTreeMap<VideoRateLimitLockKey, Arc<AsyncMutex<()>>>>>,
}

impl VideoRateLimitLocks {
    async fn lock(&self, user: &UserRef) -> OwnedMutexGuard<()> {
        let lock = {
            let mut locks = self
                .inner
                .lock()
                .expect("video rate limit lock map mutex poisoned");
            locks
                .entry(VideoRateLimitLockKey::from_user(user))
                .or_insert_with(|| Arc::new(AsyncMutex::new(())))
                .clone()
        };
        lock.lock_owned().await
    }
}

#[derive(Debug, Clone)]
pub(super) struct PersistentVideoGeneratorTool<G, M, S> {
    generator: G,
    media_store: M,
    storage: S,
    rate_limit_locks: VideoRateLimitLocks,
    turn_id: TurnId,
    turn_user: UserRef,
    provider: ProviderName,
    rate_limit: Option<VideoGenerationRateLimit>,
    description: String,
    poll_interval: Duration,
    pub(super) max_polls: u32,
}

impl<G, M, S> PersistentVideoGeneratorTool<G, M, S> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        generator: G,
        media_store: M,
        storage: S,
        rate_limit_locks: VideoRateLimitLocks,
        turn_id: TurnId,
        turn_user: UserRef,
        provider: ProviderName,
        rate_limit: Option<VideoGenerationRateLimit>,
    ) -> Self {
        Self {
            generator,
            media_store,
            storage,
            rate_limit_locks,
            turn_id,
            turn_user,
            provider,
            rate_limit,
            description: "Generate a video, save it to media storage, and return its media URI."
                .to_string(),
            poll_interval: Duration::from_secs(2),
            max_polls: 600,
        }
    }

    pub(super) fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    async fn enforce_video_rate_limit(
        &self,
        rate_limit: &VideoGenerationRateLimit,
    ) -> Result<(), BotToolError>
    where
        S: PersistentVideoStorage,
    {
        let interval_seconds = rate_limit
            .interval_seconds()
            .map_err(BotToolError::InvalidInput)?;
        let used = self
            .storage
            .count_active_video_generations(CountActiveVideoGenerations {
                platform: self.turn_user.platform.clone(),
                scope_id: self.turn_user.guild_id.clone(),
                interval_seconds,
            })
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?;
        if used >= u64::from(rate_limit.limit) {
            tracing::warn!(
                used,
                limit = rate_limit.limit,
                interval = %rate_limit.interval,
                "video generation rate limit exceeded"
            );
            return Err(BotToolError::RateLimit(format!(
                "video generation rate limit exceeded for this platform scope: {} active video generation{} per {}",
                rate_limit.limit,
                if rate_limit.limit == 1 { "" } else { "s" },
                rate_limit.interval
            )));
        }
        Ok(())
    }

    async fn submit_and_persist_video_job(
        &self,
        request: VideoRequest,
        prompt: String,
    ) -> Result<VideoJobId, BotToolError>
    where
        G: VideoGenerator,
        S: PersistentVideoStorage,
    {
        let job_id = self
            .generator
            .submit_video(request)
            .await
            .map_err(|error| BotToolError::Generator(error.to_string()))?;
        self.storage
            .create_video_job(CreateVideoJob {
                turn_id: self.turn_id,
                provider: self.provider.clone(),
                provider_job_id: job_id.as_str().to_string(),
                prompt,
            })
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?;
        tracing::info!(job = %job_id, "video job submitted and persisted");
        Ok(job_id)
    }
}

impl<G, M, S> ClientTool for PersistentVideoGeneratorTool<G, M, S>
where
    G: VideoGenerator,
    M: MediaStore,
    S: PersistentVideoStorage,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: self.description.clone(),
            input_schema: video_tool_schema(),
        }
    }

    #[tracing::instrument(
        name = "tool.generate_video",
        skip_all,
        fields(
            turn = %self.turn_id,
            provider = %self.provider,
            user = %self.turn_user.user_id,
            scope = ?self.turn_user.guild_id.as_ref().map(ExternalId::as_str),
            tool_call = %call.id
        )
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let request = video_request_from_tool_input(&self.media_store, call.input).await?;
        let prompt = request.prompt.clone();
        let job_id = if let Some(rate_limit) = &self.rate_limit
            && !rate_limit.bypasses(&self.turn_user)
        {
            let _guard = self.rate_limit_locks.lock(&self.turn_user).await;
            self.enforce_video_rate_limit(rate_limit).await?;
            self.submit_and_persist_video_job(request, prompt).await?
        } else {
            self.submit_and_persist_video_job(request, prompt).await?
        };

        for poll in 0..self.max_polls {
            match self
                .generator
                .check_video(job_id.clone())
                .await
                .map_err(|error| BotToolError::Generator(error.to_string()))?
            {
                VideoJobStatus::Pending => {
                    if poll + 1 < self.max_polls {
                        tokio::time::sleep(self.poll_interval).await;
                    }
                }
                VideoJobStatus::Done { meta } => {
                    let bytes = self
                        .generator
                        .download_video(meta.url.clone())
                        .await
                        .map_err(|error| BotToolError::Generator(error.to_string()))?;
                    let media = self
                        .media_store
                        .create_media(CreateMedia {
                            category: MediaCategory::Video,
                            bytes,
                            mime_type: None,
                            name: None,
                            extension: None,
                        })
                        .await
                        .map_err(|error| BotToolError::Media(error.to_string()))?;
                    self.storage
                        .update_video_job(UpdateVideoJob {
                            provider: self.provider.clone(),
                            provider_job_id: job_id.as_str().to_string(),
                            status: "done".to_string(),
                            output_uri: Some(media.uri().clone()),
                            error: None,
                        })
                        .await
                        .map_err(|error| BotToolError::Storage(error.to_string()))?;
                    let public_url = media.public_url().await.ok();
                    let trace_response = media_tool_trace_json(
                        media.as_ref(),
                        public_url.as_ref().map(|url| url.as_str()),
                        serde_json::json!({
                            "provider_job_id": job_id.as_str(),
                            "download_url": meta.url,
                            "duration_seconds": meta.duration_seconds,
                        }),
                    );
                    let result = media_tool_model_result_json(
                        media.as_ref(),
                        serde_json::json!({
                            "provider_job_id": job_id.as_str(),
                            "duration_seconds": meta.duration_seconds,
                        }),
                    );
                    tracing::info!(job = %job_id, uri = %media.uri(), "video job completed");
                    return Ok(ClientToolOutput {
                        result: ClientToolResultContent::Json {
                            value: result.clone(),
                        },
                        media: Vec::new(),
                        is_error: false,
                        trace_response,
                        usage: meta.usage,
                    });
                }
                VideoJobStatus::Failed { message } => {
                    self.storage
                        .update_video_job(UpdateVideoJob {
                            provider: self.provider.clone(),
                            provider_job_id: job_id.as_str().to_string(),
                            status: "failed".to_string(),
                            output_uri: None,
                            error: Some(message.clone()),
                        })
                        .await
                        .map_err(|error| BotToolError::Storage(error.to_string()))?;
                    return Err(BotToolError::Generator(format!(
                        "video generation failed: {message}"
                    )));
                }
                VideoJobStatus::Expired => {
                    self.storage
                        .update_video_job(UpdateVideoJob {
                            provider: self.provider.clone(),
                            provider_job_id: job_id.as_str().to_string(),
                            status: "expired".to_string(),
                            output_uri: None,
                            error: Some("expired".to_string()),
                        })
                        .await
                        .map_err(|error| BotToolError::Storage(error.to_string()))?;
                    return Err(BotToolError::Generator(
                        "video generation job expired".to_string(),
                    ));
                }
            }
        }

        let message = format!(
            "video generation still pending after {} polls: {}",
            self.max_polls, job_id
        );
        self.storage
            .update_video_job(UpdateVideoJob {
                provider: self.provider.clone(),
                provider_job_id: job_id.as_str().to_string(),
                status: "pending".to_string(),
                output_uri: None,
                error: Some(message.clone()),
            })
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?;
        Err(BotToolError::Generator(message))
    }
}

#[derive(Debug, Clone)]
pub(super) struct FetchMessagesTool<P, S> {
    pub(super) platforms: P,
    pub(super) storage: S,
    pub(super) default_channel: ChannelRef,
    pub(super) privacy: PrivacyMode,
}

impl<P, S> ClientTool for FetchMessagesTool<P, S>
where
    P: MessagePlatformRegistry + Clone,
    S: BotStorage + Clone,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: "Fetch recent messages from the current channel for context.".to_string(),
            input_schema: ToolInputSchema::new(serde_json::json!({
                "type": "object",
                "properties": {
                    "channel_id": {
                        "type": "string",
                        "description": "Optional platform channel id. Defaults to the current channel."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20
                    },
                    "before_message_id": {
                        "type": "string",
                        "description": "Optional platform message id to page before."
                    }
                },
                "additionalProperties": false
            })),
        }
    }

    #[tracing::instrument(
        name = "tool.fetch_messages",
        skip_all,
        fields(
            tool_call = %call.id,
            default_platform = %self.default_channel.platform,
            default_channel = %self.default_channel.channel_id,
            privacy = privacy_mode_kind(&self.privacy),
        )
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let channel = requested_channel(&self.default_channel, &call.input)?;
        if let PrivacyMode::ChannelOnly {
            channel: allowed, ..
        } = &self.privacy
            && &channel != allowed
        {
            tracing::warn!(
                requested_channel = %channel.channel_id,
                allowed_channel = %allowed.channel_id,
                "fetch_messages rejected by channel_only privacy mode"
            );
            return Err(BotToolError::InvalidInput(
                "fetch_messages is limited to the configured channel".to_string(),
            ));
        }
        let limit = call
            .input
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u16::try_from(value).ok())
            .unwrap_or(20)
            .clamp(1, 100);
        let before = call
            .input
            .get("before_message_id")
            .and_then(serde_json::Value::as_str)
            .map(|message_id| MessageRef {
                platform: channel.platform.clone(),
                guild_id: channel.guild_id.clone(),
                channel_id: channel.channel_id.clone(),
                message_id: message_id.into(),
            });
        let messages = self
            .platforms
            .fetch_messages(FetchMessages {
                channel: channel.clone(),
                limit,
                before,
            })
            .await
            .map_err(|error| BotToolError::Platform(error.to_string()))?;
        let messages =
            redact_messages_for_privacy(&self.storage, &self.privacy, &channel, messages).await?;
        tracing::info!(
            messages = messages.len(),
            limit,
            "fetched platform messages"
        );
        let mut rendered = Vec::with_capacity(messages.len());
        for message in &messages {
            rendered.push(
                self.platforms
                    .message_context(message, PlatformMessageRelationship::Fetched)
                    .await
                    .map_err(|error| BotToolError::Platform(error.to_string()))?,
            );
        }
        let value = serde_json::Value::Array(rendered);
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }
}

pub(super) async fn redact_messages_for_privacy<S>(
    storage: &S,
    privacy: &PrivacyMode,
    channel: &ChannelRef,
    messages: Vec<PlatformMessage>,
) -> Result<Vec<PlatformMessage>, BotToolError>
where
    S: BotStorage,
{
    if !matches!(privacy, PrivacyMode::OptIn) {
        return Ok(messages);
    }
    let Some(guild_id) = channel.guild_id.as_ref() else {
        return Ok(messages);
    };
    let mut redacted = Vec::with_capacity(messages.len());
    for mut message in messages {
        let opted_in = storage
            .user_privacy(
                channel.platform.clone(),
                guild_id.as_str().to_string(),
                message.author.id.user_id.as_str().to_string(),
            )
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?
            .unwrap_or(false);
        if !opted_in {
            message.content = "[redacted: user has not opted in]".to_string();
            message.mentions.clear();
            message.mention_profiles.clear();
            message.attachments.clear();
            message.reference = PlatformMessageReference::None;
        }
        redacted.push(message);
    }
    Ok(redacted)
}

#[derive(Debug, Clone)]
pub(super) struct PostStatusTool<P, S> {
    pub(super) platforms: P,
    pub(super) storage: S,
    pub(super) channel: ChannelRef,
    pub(super) reply_to: MessageRef,
    pub(super) conversation_id: ConversationId,
    pub(super) turn_id: TurnId,
}

impl<P, S> ClientTool for PostStatusTool<P, S>
where
    P: MessagePlatformRegistry + Clone,
    S: BotStorage + Clone,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: "Post a short interim status reply before slow work.".to_string(),
            input_schema: ToolInputSchema::new(serde_json::json!({
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Short status message to send to the user."
                    }
                },
                "additionalProperties": false
            })),
        }
    }

    #[tracing::instrument(
        name = "tool.post_status_message",
        skip_all,
        fields(
            tool_call = %call.id,
            conversation = %self.conversation_id,
            turn = %self.turn_id,
            platform = %self.channel.platform,
            channel = %self.channel.channel_id,
            reply_to = %self.reply_to.message_id,
        )
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let text = call
            .input
            .get("text")
            .and_then(serde_json::Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| BotToolError::InvalidInput("`text` is required".to_string()))?;
        tracing::debug!(text_chars = text.chars().count(), "posting status message");
        let posted = self
            .platforms
            .send_message(SendMessage {
                channel: self.channel.clone(),
                reply_to: Some(self.reply_to.clone()),
                content: text.to_string(),
                attachments: Vec::new(),
                suppress_embeds: true,
                open_thread: None,
            })
            .await
            .map_err(|error| BotToolError::Platform(error.to_string()))?;
        tracing::info!(
            message = %posted.id.message_id,
            channel = %posted.channel.channel_id,
            "posted status message"
        );
        self.storage
            .link_message(MessageLink {
                message: posted.id.clone(),
                conversation_id: self.conversation_id,
                turn_id: self.turn_id,
                role: "assistant_status".to_string(),
            })
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?;
        for message in &posted.extra_messages {
            self.storage
                .link_message(MessageLink {
                    message: message.clone(),
                    conversation_id: self.conversation_id,
                    turn_id: self.turn_id,
                    role: "assistant_status".to_string(),
                })
                .await
                .map_err(|error| BotToolError::Storage(error.to_string()))?;
        }
        let value = serde_json::json!({
            "message": posted.id,
            "channel": posted.channel,
            "extra_messages": posted.extra_messages,
        });
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }
}

#[derive(Debug, Clone)]
pub(super) struct AddReactionTool<P> {
    pub(super) platforms: P,
    pub(super) message: MessageRef,
}

impl<P> ClientTool for AddReactionTool<P>
where
    P: MessagePlatformRegistry + Clone,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: concat!(
                "Add one standard Unicode emoji reaction to the user message that started ",
                "this turn. Use this sparingly for compact nonverbal signals: quick ",
                "acknowledgement, warmth, topic-fit emphasis, or lightweight progress that ",
                "would be noisy as text. Do not use it to replace the final answer or the ",
                "automatic completion/error reaction. Pass exactly one Unicode emoji ",
                "glyph/sequence such as 👍, 🏊, 🔎, 🎉, or ❤️; never pass words, ",
                "shortcodes like :smile:, custom emoji syntax, markdown, or multiple emoji."
            )
            .to_string(),
            input_schema: ToolInputSchema::new(serde_json::json!({
                "type": "object",
                "required": ["emoji"],
                "properties": {
                    "emoji": {
                        "type": "string",
                        "description": "Exactly one standard Unicode emoji reaction. Do not include text, Discord :shortcodes:, custom emoji markup, markdown, or multiple emoji.",
                        "minLength": 1,
                        "maxLength": 64
                    }
                },
                "additionalProperties": false
            })),
        }
    }

    #[tracing::instrument(
        name = "tool.add_reaction",
        skip_all,
        fields(
            tool_call = %call.id,
            platform = %self.message.platform,
            channel = %self.message.channel_id,
            message = %self.message.message_id,
        )
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let emoji = reaction_emoji_from_tool_input(&call.input)?;
        tracing::debug!(emoji = %emoji, "adding reaction to current user message");
        self.platforms
            .add_reaction(
                self.message.clone(),
                ReactionKind::Unicode {
                    name: emoji.clone(),
                },
            )
            .await
            .map_err(|error| BotToolError::Platform(error.to_string()))?;
        tracing::info!(emoji = %emoji, "added reaction to current user message");
        let value = serde_json::json!({
            "message": self.message,
            "emoji": emoji,
        });
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }
}

#[derive(Debug, Clone)]
pub(super) struct UsageReportTool<S> {
    pub(super) storage: S,
    pub(super) channel: ChannelRef,
}

impl<S> ClientTool for UsageReportTool<S>
where
    S: BotStorage + Clone,
{
    type Error = BotToolError;

    fn spec(&self) -> ClientToolSpec {
        ClientToolSpec {
            description: concat!(
                "Report this bot's stored model/tool/media usage and its cost in USD. ",
                "Defaults to the current server's lifetime total; group rows per server, ",
                "channel, user, agent, provider, model, or usage kind to answer questions ",
                "like \"how much has this channel or user cost?\". Background memory-job ",
                "usage is included and grouped under the `memory` pseudo-channel."
            )
            .to_string(),
            input_schema: ToolInputSchema::new(serde_json::json!({
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": ["total", "guild", "channel", "user", "agent", "provider", "model", "kind"],
                        "default": "total",
                        "description": "Aggregation dimension for the report rows. `guild` buckets guild-less usage under `direct`; `kind` splits by usage subject such as `model_step` or `image_generation`."
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["guild", "channel", "global"],
                        "default": "guild",
                        "description": "guild = the current server (or this direct-message channel outside a server), channel = the current channel or thread only, global = every server and DM this bot serves."
                    },
                    "days": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Look-back window in days; fractions allowed. Omit for lifetime totals."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum number of report rows, costliest first."
                    }
                },
                "additionalProperties": false
            })),
        }
    }

    #[tracing::instrument(
        name = "tool.usage_report",
        skip_all,
        fields(
            tool_call = %call.id,
            platform = %self.channel.platform,
            channel = %self.channel.channel_id,
        )
    )]
    async fn call(&self, call: ClientToolCall) -> Result<ClientToolOutput, Self::Error> {
        let request = usage_report_request(&call.input, &self.channel, OffsetDateTime::now_utc())?;
        let mut groups = self
            .storage
            .usage_cost_report(request.query.clone())
            .await
            .map_err(|error| BotToolError::Storage(error.to_string()))?;
        let truncated = groups.len() > request.limit as usize;
        groups.truncate(request.limit as usize);
        let total = if request.query.group_by == UsageCostGrouping::Total {
            groups.first().cloned()
        } else {
            self.storage
                .usage_cost_report(UsageCostQuery {
                    group_by: UsageCostGrouping::Total,
                    limit: 1,
                    ..request.query.clone()
                })
                .await
                .map_err(|error| BotToolError::Storage(error.to_string()))?
                .into_iter()
                .next()
        };
        tracing::info!(
            group_by = ?request.query.group_by,
            groups = groups.len(),
            truncated,
            "built usage cost report"
        );
        let value = usage_report_value(&request, total.as_ref(), &groups, truncated);
        Ok(ClientToolOutput {
            result: ClientToolResultContent::Json {
                value: value.clone(),
            },
            media: Vec::new(),
            is_error: false,
            trace_response: value,
            usage: Vec::new(),
        })
    }
}

#[derive(Debug, Clone)]
pub(super) struct UsageReportRequest {
    pub(super) query: UsageCostQuery,
    pub(super) days: Option<f64>,
    pub(super) limit: u32,
}

pub(super) fn usage_report_request(
    input: &serde_json::Value,
    channel: &ChannelRef,
    now: OffsetDateTime,
) -> Result<UsageReportRequest, BotToolError> {
    let group_by = match tool_optional_string(input, "group_by")?
        .as_deref()
        .unwrap_or("total")
    {
        "total" => UsageCostGrouping::Total,
        "guild" => UsageCostGrouping::Guild,
        "channel" => UsageCostGrouping::Channel,
        "user" => UsageCostGrouping::User,
        "agent" => UsageCostGrouping::Agent,
        "provider" => UsageCostGrouping::Provider,
        "model" => UsageCostGrouping::Model,
        "kind" => UsageCostGrouping::Kind,
        other => {
            return Err(BotToolError::InvalidInput(format!(
                "unknown `group_by` value `{other}`"
            )));
        }
    };
    let scope = match tool_optional_string(input, "scope")?
        .as_deref()
        .unwrap_or("guild")
    {
        "guild" => match &channel.guild_id {
            Some(guild_id) => UsageCostScope::Guild {
                guild_id: guild_id.as_str().to_string(),
            },
            None => current_channel_scope(channel),
        },
        "channel" => current_channel_scope(channel),
        "global" => UsageCostScope::All,
        other => {
            return Err(BotToolError::InvalidInput(format!(
                "unknown `scope` value `{other}`"
            )));
        }
    };
    let days = match input.get("days") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => {
            let days = value
                .as_f64()
                .filter(|days| days.is_finite() && *days > 0.0);
            Some(days.ok_or_else(|| {
                BotToolError::InvalidInput("`days` must be a positive number".to_string())
            })?)
        }
    };
    let since = days.map(|days| now - time::Duration::seconds_f64(days * 86_400.0));
    let limit = match input.get("limit") {
        None | Some(serde_json::Value::Null) => 10,
        Some(value) => {
            let limit = value
                .as_u64()
                .filter(|limit| (1..=50).contains(limit))
                .ok_or_else(|| {
                    BotToolError::InvalidInput(
                        "`limit` must be an integer between 1 and 50".to_string(),
                    )
                })?;
            u32::try_from(limit).expect("limit fits u32 after range check")
        }
    };
    Ok(UsageReportRequest {
        query: UsageCostQuery {
            platform: channel.platform.clone(),
            scope,
            since,
            group_by,
            // Fetch one extra row to detect truncation.
            limit: limit + 1,
        },
        days,
        limit,
    })
}

pub(super) fn current_channel_scope(channel: &ChannelRef) -> UsageCostScope {
    UsageCostScope::Channel {
        guild_id: channel
            .guild_id
            .as_ref()
            .map(|guild_id| guild_id.as_str().to_string()),
        channel_id: channel.channel_id.as_str().to_string(),
    }
}

pub(super) fn usage_report_value(
    request: &UsageReportRequest,
    total: Option<&UsageCostRow>,
    groups: &[UsageCostRow],
    truncated: bool,
) -> serde_json::Value {
    let mut value = serde_json::json!({
        "group_by": request.query.group_by,
        "scope": request.query.scope,
        "window_days": request.days,
        "since": request.query.since.and_then(|since| {
            since.format(&time::format_description::well_known::Rfc3339).ok()
        }),
        "total": total.map(|row| usage_cost_row_value(request.query.group_by, row)),
    });
    if request.query.group_by != UsageCostGrouping::Total {
        value["groups"] = groups
            .iter()
            .map(|row| usage_cost_row_value(request.query.group_by, row))
            .collect();
        value["truncated"] = serde_json::Value::Bool(truncated);
    }
    value
}

pub(super) fn usage_cost_row_value(
    group_by: UsageCostGrouping,
    row: &UsageCostRow,
) -> serde_json::Value {
    let mut value = serde_json::to_value(row).unwrap_or_default();
    if let Some(mention) = usage_cost_row_mention(group_by, row) {
        value["mention"] = serde_json::Value::String(mention);
    }
    value
}

/// Platform mention markup the model can paste into a reply so ids render as
/// user/channel names.
pub(super) fn usage_cost_row_mention(
    group_by: UsageCostGrouping,
    row: &UsageCostRow,
) -> Option<String> {
    let key = row.key.as_deref()?;
    match group_by {
        UsageCostGrouping::User => Some(format!("<@{key}>")),
        UsageCostGrouping::Channel => {
            channel_id_from_channel_key(key).map(|channel_id| format!("<#{channel_id}>"))
        }
        _ => None,
    }
}

/// Extract the platform channel id from a storage channel key
/// (`guild:<g>:channel:<c>` or `channel:<c>`).
pub(super) fn channel_id_from_channel_key(key: &str) -> Option<&str> {
    if let Some(rest) = key.strip_prefix("guild:") {
        return rest
            .split_once(":channel:")
            .map(|(_, channel_id)| channel_id);
    }
    key.strip_prefix("channel:")
}

#[derive(Debug, Error)]
pub(super) enum BotToolError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("platform error: {0}")]
    Platform(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("rate limit: {0}")]
    RateLimit(String),
    #[error("generator error: {0}")]
    Generator(String),
    #[error("media error: {0}")]
    Media(String),
}

pub(super) fn reaction_emoji_from_tool_input(
    input: &serde_json::Value,
) -> Result<String, BotToolError> {
    let emoji = tool_required_string(input, "emoji")?;
    validate_reaction_emoji(&emoji)?;
    if is_reserved_tool_reaction(&emoji) {
        return Err(reserved_reaction_emoji());
    }
    Ok(emoji)
}

pub(super) fn validate_reaction_emoji(emoji: &str) -> Result<(), BotToolError> {
    if is_keycap_emoji(emoji) {
        return Ok(());
    }

    let mut has_emoji_char = false;
    let mut non_component_base_count = 0usize;
    let mut regional_indicator_count = 0usize;
    let mut scalar_count = 0usize;
    let mut saw_zwj = false;
    let mut previous_can_join = false;
    let mut previous_was_zwj = false;

    for ch in emoji.chars() {
        scalar_count += 1;
        if scalar_count > MAX_REACTION_EMOJI_SCALARS
            || ch.is_control()
            || ch.is_whitespace()
            || is_text_presentation_selector(ch)
            || is_keycap_base(ch)
        {
            return Err(invalid_reaction_emoji());
        }

        if is_zwj(ch) {
            if !previous_can_join {
                return Err(invalid_reaction_emoji());
            }
            saw_zwj = true;
            previous_can_join = false;
            previous_was_zwj = true;
            continue;
        }

        if is_emoji_presentation_selector(ch) || is_tag_character(ch) {
            if !has_emoji_char || previous_was_zwj {
                return Err(invalid_reaction_emoji());
            }
            previous_was_zwj = false;
            continue;
        }

        if !ch.is_emoji_char_or_emoji_component() {
            return Err(invalid_reaction_emoji());
        }

        if ch.is_emoji_char() {
            has_emoji_char = true;
            previous_can_join = true;
            if is_regional_indicator(ch) {
                regional_indicator_count += 1;
            } else if !ch.is_emoji_component() {
                non_component_base_count += 1;
            }
        }
        previous_was_zwj = false;
    }

    if scalar_count == 0 || !has_emoji_char || previous_was_zwj {
        return Err(invalid_reaction_emoji());
    }

    if regional_indicator_count > 0 {
        if regional_indicator_count == 2 && non_component_base_count == 0 && !saw_zwj {
            return Ok(());
        }
        return Err(invalid_reaction_emoji());
    }

    if non_component_base_count == 0 || (non_component_base_count > 1 && !saw_zwj) {
        return Err(invalid_reaction_emoji());
    }

    Ok(())
}

pub(super) fn invalid_reaction_emoji() -> BotToolError {
    BotToolError::InvalidInput(
        "`emoji` must be exactly one standard Unicode emoji; text, shortcodes, custom emoji, and multiple emoji are not allowed"
            .to_string(),
    )
}

pub(super) fn reserved_reaction_emoji() -> BotToolError {
    BotToolError::InvalidInput(
        "`emoji` is reserved for Chudbot system status/control reactions".to_string(),
    )
}

pub(super) fn is_reserved_tool_reaction(emoji: &str) -> bool {
    RESERVED_TOOL_REACTIONS.contains(&emoji)
}

pub(super) fn is_keycap_emoji(emoji: &str) -> bool {
    let mut chars = emoji.chars();
    let Some(base) = chars.next() else {
        return false;
    };
    if !is_keycap_base(base) {
        return false;
    }
    match chars.next() {
        Some('\u{20E3}') => chars.next().is_none(),
        Some(ch) if is_emoji_presentation_selector(ch) => {
            matches!(chars.next(), Some('\u{20E3}')) && chars.next().is_none()
        }
        _ => false,
    }
}

pub(super) fn is_keycap_base(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '#' | '*')
}

pub(super) async fn video_request_from_tool_input<M>(
    media_store: &M,
    input: serde_json::Value,
) -> Result<VideoRequest, BotToolError>
where
    M: MediaStore,
{
    let prompt = tool_required_string(&input, "prompt")?;
    let image = match input.get("image").or_else(|| input.get("image_url")) {
        Some(value) => {
            Some(resolve_tool_media_arg(media_store, MediaCategory::Image, value).await?)
        }
        None => None,
    };
    Ok(VideoRequest {
        prompt,
        image,
        duration_seconds: tool_optional_u8_bounded(&input, "duration_seconds", 15)?,
        aspect_ratio: tool_optional_string(&input, "aspect_ratio")?,
        resolution: tool_optional_string(&input, "resolution")?,
        model: tool_optional_string(&input, "model")?.map(ModelId::new),
    })
}

pub(super) async fn audio_transcription_request_from_tool_input<M>(
    media_store: &M,
    input: serde_json::Value,
) -> Result<AudioTranscriptionRequest, BotToolError>
where
    M: MediaStore,
{
    let audio_value = input
        .get("audio_uri")
        .or_else(|| input.get("audio"))
        .ok_or_else(|| BotToolError::InvalidInput("`audio_uri` is required".to_string()))?;
    let audio = resolve_tool_media_arg(media_store, MediaCategory::Audio, audio_value).await?;
    let keyterms = match tool_optional_string_list(&input, "keyterm")? {
        Some(keyterms) => keyterms,
        None => tool_optional_string_list(&input, "keyterms")?.unwrap_or_default(),
    };
    Ok(AudioTranscriptionRequest {
        audio,
        language: tool_optional_string(&input, "language")?,
        keyterms,
        model: tool_optional_string(&input, "model")?.map(ModelId::new),
    })
}

pub(super) async fn resolve_tool_media_arg<M>(
    media_store: &M,
    category: MediaCategory,
    value: &serde_json::Value,
) -> Result<chudbot_api::BoxedMediaRef, BotToolError>
where
    M: MediaStore,
{
    let text = value.as_str().ok_or_else(|| {
        BotToolError::InvalidInput("media references must be strings".to_string())
    })?;
    if text.starts_with("http://") || text.starts_with("https://") {
        return Ok(UrlMediaRef::new(category, text, "application/octet-stream").boxed());
    }
    media_store
        .media_from_uri(&MediaUri::new(text))
        .await
        .map_err(|error| BotToolError::Media(error.to_string()))
}

pub(super) fn tool_required_string(
    input: &serde_json::Value,
    field: &str,
) -> Result<String, BotToolError> {
    input
        .get(field)
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_string)
        .ok_or_else(|| BotToolError::InvalidInput(format!("`{field}` is required")))
}

pub(super) fn tool_optional_string(
    input: &serde_json::Value,
    field: &str,
) -> Result<Option<String>, BotToolError> {
    let Some(value) = input.get(field) else {
        return Ok(None);
    };
    value
        .as_str()
        .map(str::to_string)
        .map(Some)
        .ok_or_else(|| BotToolError::InvalidInput(format!("`{field}` must be a string")))
}

pub(super) fn tool_optional_string_list(
    input: &serde_json::Value,
    field: &str,
) -> Result<Option<Vec<String>>, BotToolError> {
    let Some(value) = input.get(field) else {
        return Ok(None);
    };
    if let Some(text) = value.as_str() {
        return Ok(Some(vec![text.to_string()]));
    }
    let Some(values) = value.as_array() else {
        return Err(BotToolError::InvalidInput(format!(
            "`{field}` must be a string or array of strings"
        )));
    };
    values
        .iter()
        .map(|value| {
            value.as_str().map(str::to_string).ok_or_else(|| {
                BotToolError::InvalidInput(format!("`{field}` must only contain strings"))
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

pub(super) fn tool_optional_u8(
    input: &serde_json::Value,
    field: &str,
) -> Result<Option<u8>, BotToolError> {
    let Some(value) = input.get(field) else {
        return Ok(None);
    };
    let Some(value) = value.as_u64() else {
        return Err(BotToolError::InvalidInput(format!(
            "`{field}` must be an integer"
        )));
    };
    u8::try_from(value)
        .map(Some)
        .map_err(|_| BotToolError::InvalidInput(format!("`{field}` is too large")))
}

pub(super) fn tool_optional_u8_bounded(
    input: &serde_json::Value,
    field: &str,
    max: u8,
) -> Result<Option<u8>, BotToolError> {
    let value = tool_optional_u8(input, field)?;
    if let Some(value) = value
        && value > max
    {
        return Err(BotToolError::InvalidInput(format!(
            "`{field}` must be at most {max}"
        )));
    }
    Ok(value)
}

pub(super) fn media_tool_trace_json(
    media: &dyn chudbot_api::MediaRef,
    public_url: Option<&str>,
    extra: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "uri": media.uri().as_str(),
        "category": media.category(),
        "name": media.name(),
        "mime_type": media.mime_type(),
        "size_bytes": media.size_bytes(),
        "public_url": public_url,
        "extra": extra,
    })
}

pub(super) fn media_tool_model_result_json(
    media: &dyn chudbot_api::MediaRef,
    extra: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "uri": media.uri().as_str(),
        "category": media.category(),
        "mime_type": media.mime_type(),
        "size_bytes": media.size_bytes(),
        "delivery": {
            "platform_reply": "The generated media will be attached to the final platform reply automatically. Do not paste media URIs, filenames, public URLs, or markdown image/video links in user-facing text."
        },
        "extra": extra,
    })
}

pub(super) fn audio_transcription_model_result_json(
    transcription: &AudioTranscription,
) -> serde_json::Value {
    serde_json::json!({
        "text": transcription.text,
        "language": transcription.language,
        "duration_seconds": transcription.duration_seconds,
        "words": transcription.words,
        "channels": transcription.channels,
        "model": transcription.model.as_ref().map(ModelId::as_str),
    })
}

pub(super) fn media_uri_from_tool_input(
    input: &serde_json::Value,
) -> Result<MediaUri, BotToolError> {
    let uri = tool_required_string(input, "uri")?;
    if !uri.starts_with("file://") {
        return Err(BotToolError::InvalidInput(
            "`uri` must be a stored file:// media URI".to_string(),
        ));
    }
    Ok(MediaUri::new(uri))
}

pub(super) fn media_access_metadata_json(
    media: &dyn chudbot_api::MediaRef,
    extra: serde_json::Value,
) -> serde_json::Value {
    let mut value = serde_json::json!({
        "uri": media.uri().as_str(),
        "category": media.category(),
        "name": media.name(),
        "mime_type": media.mime_type(),
        "size_bytes": media.size_bytes(),
    });
    if let (Some(value), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
        for (key, extra_value) in extra {
            value.insert(key.clone(), extra_value.clone());
        }
    }
    value
}

pub(super) fn asset_uri_tool_schema() -> ToolInputSchema {
    ToolInputSchema::new(serde_json::json!({
        "type": "object",
        "required": ["uri"],
        "properties": {
            "uri": {
                "type": "string",
                "description": "A stored Chudbot file:// media URI such as file://images/abc.jpg, file://videos/abc.mp4, file://audio/abc.ogg, or file://avatars/abc.png. Do not pass local filesystem paths or public URLs."
            }
        },
        "additionalProperties": false
    }))
}

pub(super) fn audio_transcription_tool_schema() -> ToolInputSchema {
    ToolInputSchema::new(serde_json::json!({
        "type": "object",
        "required": ["audio_uri"],
        "properties": {
            "audio_uri": {
                "type": "string",
                "description": "A file://audio/... URI from the message JSON audio_attachments or attachment audio_uri field."
            },
            "audio": {
                "type": "string",
                "description": "Alias for audio_uri."
            },
            "language": {
                "type": "string",
                "description": "Optional language code such as en, fr, de, or ja for text formatting."
            },
            "keyterm": {
                "oneOf": [
                    { "type": "string" },
                    { "type": "array", "items": { "type": "string" } }
                ],
                "description": "Optional key term or terms to bias transcription toward."
            },
            "keyterms": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Alias for keyterm when passing multiple terms."
            },
            "model": {
                "type": "string",
                "description": "Optional provider-specific transcription model id."
            }
        },
        "additionalProperties": false
    }))
}

pub(super) fn video_tool_schema() -> ToolInputSchema {
    ToolInputSchema::new(serde_json::json!({
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The video prompt."
            },
            "image": {
                "type": "string",
                "description": "Optional media URI or public URL for an image to animate. Use file:// media URIs from prior tool results; do not invent local filesystem paths."
            },
            "image_url": {
                "type": "string",
                "description": "Alias for image."
            },
            "duration_seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": 15
            },
            "aspect_ratio": {
                "type": "string",
                "description": "Optional provider-specific aspect ratio."
            },
            "resolution": {
                "type": "string",
                "description": "Optional provider-specific resolution or quality tier."
            },
            "model": {
                "type": "string",
                "description": "Optional provider-specific model id."
            }
        },
        "additionalProperties": false
    }))
}

#[derive(Debug, Default)]
pub(super) struct GeneratedReplyMedia {
    pub(super) attachments: Vec<OutgoingAttachment>,
    pub(super) public_urls: Vec<String>,
}

pub(super) async fn generated_reply_media<M>(
    media_store: &M,
    trace: &[ToolTrace],
) -> GeneratedReplyMedia
where
    M: MediaStore,
{
    let uris = media_uris_from_tool_traces(trace);
    let mut media = GeneratedReplyMedia {
        attachments: Vec::with_capacity(uris.len()),
        public_urls: Vec::new(),
    };
    for uri in uris {
        let media_ref = match media_store.media_from_uri(&uri).await {
            Ok(media) => media,
            Err(error) => {
                tracing::warn!(error = %error, uri = %uri, "generated media was not found");
                continue;
            }
        };
        if media_ref.size_bytes() > MAX_OUTGOING_ATTACHMENT_BYTES as u64 {
            push_oversized_generated_media_url(
                media_ref.as_ref(),
                media_ref.size_bytes(),
                &mut media.public_urls,
            )
            .await;
            continue;
        }
        let loaded = match media_ref.load().await {
            Ok(loaded) => loaded,
            Err(error) => {
                tracing::warn!(error = %error, uri = %uri, "failed to load generated media");
                continue;
            }
        };
        if loaded.bytes.len() > MAX_OUTGOING_ATTACHMENT_BYTES {
            push_oversized_generated_media_url(
                loaded.media.as_ref(),
                loaded.bytes.len() as u64,
                &mut media.public_urls,
            )
            .await;
            continue;
        }
        tracing::debug!(
            uri = %uri,
            filename = loaded.media.name(),
            mime_type = loaded.media.mime_type(),
            bytes = loaded.bytes.len(),
            "prepared generated media attachment"
        );
        media.attachments.push(OutgoingAttachment {
            filename: loaded.media.name().to_string(),
            content_type: loaded.media.mime_type().to_string(),
            bytes: loaded.bytes,
        });
    }
    media
}

pub(super) async fn push_oversized_generated_media_url(
    media: &dyn MediaRef,
    bytes: u64,
    public_urls: &mut Vec<String>,
) {
    match media.public_url().await {
        Ok(public_url) => {
            tracing::warn!(
                uri = %media.uri(),
                bytes,
                limit = MAX_OUTGOING_ATTACHMENT_BYTES,
                public_url = %public_url,
                "generated media exceeds outgoing attachment size limit; using public URL"
            );
            push_unique_string(public_urls, public_url.as_str());
        }
        Err(error) => {
            tracing::warn!(
                error = %error,
                uri = %media.uri(),
                bytes,
                limit = MAX_OUTGOING_ATTACHMENT_BYTES,
                "generated media exceeds outgoing attachment size limit but no public URL is available"
            );
        }
    }
}

pub(super) fn append_generated_media_public_urls(
    mut text: String,
    public_urls: &[String],
) -> String {
    if public_urls.is_empty() {
        return text;
    }

    let trimmed_len = text.trim_end().len();
    text.truncate(trimmed_len);
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    if public_urls.len() == 1 {
        text.push_str("Attached media: ");
        text.push_str(&public_urls[0]);
        return text;
    }

    text.push_str("Attached media:\n");
    for public_url in public_urls {
        text.push_str("- ");
        text.push_str(public_url);
        text.push('\n');
    }
    let trimmed_len = text.trim_end().len();
    text.truncate(trimmed_len);
    text
}

pub(super) fn media_uris_from_tool_traces(trace: &[ToolTrace]) -> Vec<MediaUri> {
    let mut seen = Vec::<String>::new();
    let mut out = Vec::new();
    for trace in trace {
        let ToolTrace::Client { trace } = trace else {
            continue;
        };
        if trace.result.is_error {
            continue;
        }
        if !tool_trace_delivers_reply_media(trace.call.name.as_str()) {
            continue;
        }
        let Some(uri) = trace
            .trace_response
            .get("uri")
            .or_else(|| trace.trace_response.get("image_uri"))
            .or_else(|| trace.trace_response.get("video_uri"))
            .and_then(serde_json::Value::as_str)
            .filter(|uri| uri.starts_with("file://"))
        else {
            continue;
        };
        if seen.iter().any(|seen| seen == uri) {
            continue;
        }
        seen.push(uri.to_string());
        out.push(MediaUri::new(uri));
    }
    out
}

pub(super) fn generated_media_reply_refs(trace: &[ToolTrace]) -> Vec<String> {
    let mut out = Vec::new();
    for trace in trace {
        let ToolTrace::Client { trace } = trace else {
            continue;
        };
        if trace.result.is_error {
            continue;
        }
        if !tool_trace_delivers_reply_media(trace.call.name.as_str()) {
            continue;
        }
        collect_generated_media_reply_refs(&trace.trace_response, &mut out);
        if let ClientToolResultContent::Json { value } = &trace.result.content {
            collect_generated_media_reply_refs(value, &mut out);
        }
    }
    out
}

pub(super) fn tool_trace_delivers_reply_media(name: &str) -> bool {
    matches!(
        name,
        GENERATE_IMAGE_TOOL | GENERATE_VIDEO_TOOL | ATTACH_ASSET_TOOL
    )
}

pub(super) fn collect_generated_media_reply_refs(value: &serde_json::Value, out: &mut Vec<String>) {
    for key in ["public_url", "uri", "image_uri", "video_uri"] {
        let Some(reference) = value.get(key).and_then(serde_json::Value::as_str) else {
            continue;
        };
        if reference.is_empty() || out.iter().any(|seen| seen == reference) {
            continue;
        }
        out.push(reference.to_string());
    }
}

pub(super) fn replay_asset_belongs_to_user_turn(asset: &TurnAsset) -> bool {
    asset.source.starts_with("platform:")
}

pub(super) fn append_generated_media_replay(
    transcript: &mut Transcript,
    turn_id: TurnId,
    media_refs: Vec<String>,
    mut media_blocks: Vec<ContentBlock>,
) {
    if media_blocks.is_empty() {
        return;
    }

    let mut text = "Generated media attached to the previous assistant reply.".to_string();
    if !media_refs.is_empty() {
        text.push_str(" Image reference IDs available for tool calls: ");
        text.push_str(&media_refs.join(", "));
        text.push_str(concat!(
            ". Use these exact IDs in generate_image.reference_images when the user asks to ",
            "edit, restyle, transform, or make a variation of the images."
        ));
    }

    let mut blocks = Vec::with_capacity(media_blocks.len() + 1);
    blocks.push(ContentBlock::Text { text });
    blocks.append(&mut media_blocks);
    transcript.push(TranscriptTurn {
        role: TurnRole::User,
        blocks,
        metadata: transcript_message_metadata(turn_transcript_message_id(
            turn_id,
            "assistant_media",
        )),
    });
}

pub(super) fn append_client_tool_replay(transcript: &mut Transcript, traces: &[ToolTrace]) {
    let mut call_blocks = Vec::new();
    let mut result_blocks = Vec::new();
    for trace in traces {
        let ToolTrace::Client { trace } = trace else {
            continue;
        };
        call_blocks.push(ContentBlock::ClientToolCall(trace.call.clone()));
        result_blocks.push(ContentBlock::ClientToolResult(trace.result.clone()));
    }
    if call_blocks.is_empty() {
        return;
    }
    transcript.push(TranscriptTurn {
        role: TurnRole::Assistant,
        blocks: call_blocks,
        metadata: serde_json::Value::Null,
    });
    transcript.push(TranscriptTurn {
        role: TurnRole::User,
        blocks: result_blocks,
        metadata: serde_json::Value::Null,
    });
}

pub(super) async fn media_reply_refs_from_transcript(transcript: &Transcript) -> Vec<String> {
    let mut out = Vec::new();
    for turn in &transcript.turns {
        for block in &turn.blocks {
            let ContentBlock::Media { media } = block else {
                if let ContentBlock::ClientToolResult(result) = block
                    && let ClientToolResultContent::Json { value } = &result.content
                {
                    collect_generated_media_reply_refs(value, &mut out);
                }
                continue;
            };
            push_unique_string(&mut out, media.uri().as_str());
            if let Ok(public_url) = media.public_url().await {
                push_unique_string(&mut out, public_url.as_str());
            }
        }
    }
    out
}

pub(super) fn push_unique_string(out: &mut Vec<String>, value: &str) {
    if value.is_empty() || out.iter().any(|seen| seen == value) {
        return;
    }
    out.push(value.to_string());
}

pub(super) fn append_model_step_replay(
    transcript: &mut Transcript,
    model_steps: &[ModelStepTrace],
    traces: &[ToolTrace],
    assistant_content: Option<&str>,
) -> bool {
    if model_steps.is_empty() {
        return false;
    }

    let client_results = client_tool_results_by_id(traces);
    let mut consumed_results = BTreeSet::new();
    for (index, step) in model_steps.iter().enumerate() {
        let is_final_step = index + 1 == model_steps.len();
        let mut assistant_blocks = Vec::new();
        if let Some(continuation) = &step.continuation {
            assistant_blocks.push(ContentBlock::Continuation(continuation.clone()));
        }
        if is_final_step
            && let Some(answer) = assistant_content
            && !answer.is_empty()
        {
            assistant_blocks.push(ContentBlock::Text {
                text: answer.to_string(),
            });
        }
        if !assistant_blocks.is_empty() {
            transcript.push(TranscriptTurn {
                role: TurnRole::Assistant,
                blocks: assistant_blocks,
                metadata: serde_json::Value::Null,
            });
        }

        let call_ids = step
            .continuation
            .as_ref()
            .map(provider_client_tool_call_ids)
            .unwrap_or_default();
        let mut result_blocks = Vec::new();
        for call_id in call_ids {
            if consumed_results.contains(&call_id) {
                continue;
            }
            if let Some(result) = client_results.get(&call_id) {
                consumed_results.insert(call_id);
                result_blocks.push(ContentBlock::ClientToolResult(result.clone()));
            }
        }

        if step.kind == ModelStepKind::ClientTools
            && step.continuation.is_none()
            && result_blocks.is_empty()
        {
            for (call_id, result) in &client_results {
                if consumed_results.insert(call_id.clone()) {
                    result_blocks.push(ContentBlock::ClientToolResult(result.clone()));
                }
            }
        }

        if !result_blocks.is_empty() {
            transcript.push(TranscriptTurn {
                role: TurnRole::User,
                blocks: result_blocks,
                metadata: serde_json::Value::Null,
            });
        }
    }

    true
}

pub(super) fn client_tool_results_by_id(
    traces: &[ToolTrace],
) -> BTreeMap<String, ClientToolResult> {
    let mut results = BTreeMap::new();
    for trace in traces {
        let ToolTrace::Client { trace } = trace else {
            continue;
        };
        results.insert(
            trace.result.tool_use_id.as_str().to_string(),
            trace.result.clone(),
        );
    }
    results
}

pub(super) fn provider_client_tool_call_ids(
    continuation: &chudbot_api::ProviderContinuation,
) -> Vec<String> {
    let mut ids = Vec::new();
    collect_provider_client_tool_call_ids(&continuation.data, &mut ids);
    ids
}

pub(super) fn collect_provider_client_tool_call_ids(
    value: &serde_json::Value,
    out: &mut Vec<String>,
) {
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                collect_provider_client_tool_call_ids(item, out);
            }
        }
        serde_json::Value::Object(object) => {
            if object.get("type").and_then(serde_json::Value::as_str) == Some("function_call")
                && let Some(id) = object
                    .get("call_id")
                    .or_else(|| object.get("id"))
                    .and_then(serde_json::Value::as_str)
                && !out.iter().any(|seen| seen == id)
            {
                out.push(id.to_string());
            }
        }
        _ => {}
    }
}

pub(super) fn strip_generated_media_refs(text: &str, refs: &[String]) -> String {
    if refs.is_empty() {
        return text.to_string();
    }

    let mut out = text.to_string();
    for reference in refs {
        if reference.is_empty() {
            continue;
        }
        while let Some(index) = out.find(reference) {
            let (start, end) = markdown_link_bounds(&out, index, reference.len())
                .unwrap_or((index, index + reference.len()));
            out.replace_range(start..end, "");
        }
    }
    normalize_stripped_reply(&out)
}

pub(super) fn markdown_link_bounds(
    text: &str,
    reference_start: usize,
    reference_len: usize,
) -> Option<(usize, usize)> {
    let open_paren = reference_start.checked_sub(1)?;
    if text.as_bytes().get(open_paren) != Some(&b'(') {
        return None;
    }
    let close_paren = reference_start.checked_add(reference_len)?;
    if text.as_bytes().get(close_paren) != Some(&b')') {
        return None;
    }
    let before_open = &text[..open_paren];
    if !before_open.ends_with(']') {
        return None;
    }
    let close_bracket = before_open.len().checked_sub(1)?;
    let open_bracket = before_open[..close_bracket].rfind('[')?;
    let start = if open_bracket > 0 && text.as_bytes().get(open_bracket - 1) == Some(&b'!') {
        open_bracket - 1
    } else {
        open_bracket
    };
    Some((start, close_paren + 1))
}

pub(super) fn normalize_stripped_reply(text: &str) -> String {
    let mut lines = Vec::new();
    let mut previous_blank = true;
    for line in text.lines() {
        let line = line.trim_end();
        let blank = line.trim().is_empty();
        if blank {
            if !previous_blank {
                lines.push(String::new());
            }
        } else {
            lines.push(line.to_string());
        }
        previous_blank = blank;
    }
    while lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}
