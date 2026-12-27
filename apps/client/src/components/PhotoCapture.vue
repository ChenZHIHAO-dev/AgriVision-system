<script setup lang="ts">
import { computed, ref } from 'vue'
import CropAtlas from './CropAtlas.vue'
import DiseaseExamples from './DiseaseExamples.vue'
import { asset } from '../lib/assets'
import { dateLabel } from '../lib/options'
import AppIcon from './AppIcon.vue'
import { imageUrl, type CaseRecord, type KnowledgeCard, type Source } from '../lib/api'
const props = defineProps<{
  cards?: KnowledgeCard[]
  records?: CaseRecord[]
  loggedIn?: boolean
  busy: boolean
  loading: boolean
  lastResult?: CaseRecord | null
  desktopWeb?: boolean
  pausedUpload?: string
  retentionNotice?: string
}>()
const emit = defineEmits<{
  card: [card: KnowledgeCard]
  source: [source: Source]
  history: []
  library: [crop: string]
  open: [id: string]
  capture: [source: 'camera' | 'album']
  resume: []
  result: []
  'retry-upload': []
}>()
const tipsOpen = ref(false)
const recent = computed(() =>
  (props.records || []).filter((item) => item.images.length).slice(0, 3),
)
</script>
<template>
  <view class="photo-page" :class="{ 'photo-desktop': desktopWeb }">
    <view class="diagnosis-heading"
      ><view
        ><text class="diagnosis-title">作物诊断</text
        ><text class="diagnosis-caption">观察症状，找到下一步</text></view
      ><button aria-label="查看诊断记录" @click="emit('history')">
        <AppIcon name="history" :size="23" /></button
    ></view>
    <view class="diagnosis-layout"
      ><view class="diagnosis-main">
        <view class="photo-panel">
          <view class="camera-stage">
            <view class="capture-upload-area">
              <view class="diagnosis-visual" aria-label="番茄植株展示与近照拍摄提示">
                <image
                  class="diagnosis-plant"
                  :src="asset('crop-photos/tomato-plant.jpg')"
                  mode="aspectFill"
                />
                <view class="diagnosis-leaf" aria-label="拍摄异常部位近照">
                  <AppIcon name="camera" :size="32" /><text>拍清异常部位</text>
                </view>
              </view>
              <text class="camera-visual-caption">番茄植株展示 · 请另拍清晰异常近照</text>
              <text class="camera-title">拍照识别作物病症</text>
              <text class="camera-description">对准病症部位，保持清晰、光线充足</text>
              <text v-if="retentionNotice" class="capture-retention-note">{{ retentionNotice }}</text>
              <view class="capture-actions">
                <button
                  class="button primary capture-primary"
                  :disabled="busy || loading"
                  :aria-label="desktopWeb ? '从电脑上传作物照片' : '拍摄作物照片'"
                  @click="emit('capture', desktopWeb ? 'album' : 'camera')"
                >
                  <AppIcon :name="desktopWeb ? 'upload' : 'camera'" white :size="21" /><text>{{
                    desktopWeb ? '上传照片识别' : '拍照识别'
                  }}</text>
                </button>
                <button
                  v-if="!desktopWeb"
                  class="button secondary album-button"
                  :disabled="busy || loading"
                  @click="emit('capture', 'album')"
                >
                  <AppIcon name="image" :size="20" /><text>从相册选</text>
                </button>
              </view>
            </view>
            <text class="capture-format">JPG、PNG、WebP · 单张不超过 8MB</text>
          </view>
        </view>
        <!-- #ifdef H5 -->
        <view v-if="pausedUpload" class="paused-upload">
          <text role="status">当前网络已断开。照片暂留在本页，联网后可继续上传。</text>
          <button class="button quiet" @click="emit('retry-upload')">
            继续上传{{ pausedUpload }}照片
          </button>
        </view>
        <!-- #endif -->
        <button v-if="lastResult" class="recent-result" @click="emit('result')">
          <image :src="imageUrl(lastResult)" mode="aspectFill" />
          <view
            ><text>查看本次识别</text><text>{{ lastResult.title }}</text></view
          >
          <AppIcon name="right" :size="18" />
        </button>
        <view class="photo-guidance"
          ><button class="guidance-toggle" :aria-expanded="tipsOpen" @click="tipsOpen = !tipsOpen">
            <view><AppIcon name="info" :size="18" /><text>怎样拍得更清楚？</text></view
            ><AppIcon :name="tipsOpen ? 'close' : 'chevron'" :size="18" /></button
          ><view v-if="tipsOpen" class="guide-steps"
            ><view
              ><image
                :src="asset('crop-photos/tomato-plant.jpg')"
                mode="aspectFit"
                aria-label="整株拍摄示意"
              /><text>整株环境</text><text>让叶、茎或果实特征完整入镜</text></view
            ><view
              ><view class="guide-symbol" aria-label="异常近照拍摄提示"
                ><AppIcon name="camera" :size="28" /></view
              ><text>异常近照</text><text>对准病斑，光线充足、画面清晰</text></view
            ><view
              ><view class="guide-symbol" aria-label="补充角度拍摄提示"
                ><AppIcon name="camera" :size="28" /></view
              ><text>补充角度</text><text>识别后可补拍叶背和其他部位</text></view
            ></view
          ></view
        >
        <view class="diagnosis-records"
          ><view class="diagnosis-section-heading"
            ><text>最近诊断</text
            ><button @click="emit('history')">
              全部记录<AppIcon name="right" :size="15" /></button></view
          ><view v-if="loggedIn && recent.length" class="diagnosis-record-list"
            ><button v-for="record in recent" :key="record.id" @click="emit('open', record.id)">
              <image :src="imageUrl(record)" mode="aspectFill" /><view
                ><text>{{ record.title }}</text
                ><text>{{ record.crop_name }} · {{ dateLabel(record.updated_at) }}</text></view
              ><AppIcon name="right" :size="16" /></button></view
          ><view v-else class="diagnosis-empty"
            ><AppIcon name="history" :size="26" /><view
              ><text>{{ loggedIn ? '还没有诊断记录' : '登录后查看诊断记录' }}</text
              ><text>拍摄异常部位，识别后可以在这里继续查看。</text></view
            ><button v-if="!loggedIn" @click="emit('history')">登录</button></view
          ></view
        > </view
      ><view class="diagnosis-reference">
        <CropAtlas
          compact
          title="按作物查病害"
          @open="emit('library', $event)"
          @source="emit('source', $event)"
        />
      </view>
    </view>
    <DiseaseExamples
      :cards="cards || []"
      @open="emit('card', $event)"
      @source="emit('source', $event)"
    />
    <text class="photo-tip">识别后可继续补充叶背和整株照片，帮助了解实际情况。</text>
  </view>
</template>
<style scoped>
.capture-retention-note { display: block; margin: 12px 0; padding: 12px; text-align: left; border: 1px solid var(--line); border-radius: 10px; font-size: 13px; line-height: 1.8; color: var(--ink); }
</style>
<style scoped>
.photo-page {
  width: 100%;
  margin: 0 0 20px;
}
.diagnosis-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 0 0 20px;
  gap: 12px;
}
.diagnosis-title {
  display: block;
  font-size: 28px;
  font-weight: 700;
  line-height: 1.4;
}
.diagnosis-caption {
  display: block;
  color: var(--muted);
  font-size: 13px;
  margin-top: 4px;
}
.diagnosis-heading > button {
  display: flex;
  align-items: center;
  justify-content: center;
  min-width: 44px;
  min-height: 44px;
}
.photo-panel {
  background: var(--surface);
  border-radius: 14px;
  box-shadow: var(--shadow);
  overflow: hidden;
}
.camera-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 0 16px 16px;
}
.capture-upload-area {
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 100%;
  padding: 8px 0 0;
  color: var(--ink);
}
.camera-title {
  display: block;
  font-size: 20px;
  font-weight: 650;
  margin-top: 16px;
}
.camera-description {
  display: block;
  text-align: center;
  font-size: 12px;
  line-height: 1.6;
  color: var(--muted);
  margin: 6px 4px 0;
}
.capture-actions {
  display: flex;
  width: 100%;
  margin-top: 8px;
}
.album-button {
  flex: 1;
  min-height: 44px;
  padding: 8px 12px;
  border: 0;
  border-radius: 24px;
  gap: 8px;
  font-size: 14px;
  background: var(--elevated);
}
.capture-format {
  display: block;
  text-align: center;
  margin-top: 10px;
  color: var(--muted);
  font-size: 11px;
}
.photo-guidance {
  background: var(--surface);
  border-radius: 12px;
  margin-top: 14px;
}
.guidance-toggle {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 12px 16px;
  min-height: 48px;
  font-size: 14px;
}
.guidance-toggle > view {
  display: flex;
  align-items: center;
  gap: 8px;
}
.guide-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding: 8px 16px 20px;
}
.guide-steps > view {
  display: flex;
  flex-direction: column;
  gap: 7px;
  align-items: flex-start;
}
.guide-symbol {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 76px;
  background: var(--elevated);
  border-radius: 8px;
}
.guide-steps image {
  width: 100%;
  height: 76px;
  border-radius: 8px;
}
.guide-steps text {
  font-size: 13px;
  font-weight: 600;
}
.guide-steps text:last-child {
  font-size: 12px;
  font-weight: 400;
  color: var(--muted);
}
.diagnosis-records {
  margin-top: 28px;
}
.diagnosis-section-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
  gap: 8px;
}
.diagnosis-section-heading > text {
  font-size: 22px;
  font-weight: 700;
}
.diagnosis-section-heading button {
  display: flex;
  align-items: center;
  gap: 4px;
  min-height: 44px;
  font-size: 13px;
  color: var(--muted);
}
.diagnosis-record-list {
  background: var(--surface);
  border-radius: 12px;
  padding: 0 14px;
}
.diagnosis-record-list button {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  text-align: left;
  padding: 14px 0;
  border-bottom: 1px solid var(--line);
}
.diagnosis-record-list button:last-child {
  border-bottom: 0;
}
.diagnosis-record-list image {
  width: 54px;
  height: 54px;
  border-radius: 8px;
  flex-shrink: 0;
}
.diagnosis-record-list button > view {
  flex: 1;
  min-width: 0;
}
.diagnosis-record-list text {
  display: block;
  font-size: 14px;
}
.diagnosis-record-list text:last-child {
  color: var(--muted);
  font-size: 12px;
  margin-top: 3px;
}
.diagnosis-empty {
  display: flex;
  gap: 12px;
  align-items: center;
  padding: 20px 16px;
  border-radius: 12px;
  background: var(--surface);
}
.diagnosis-empty > view {
  flex: 1;
}
.diagnosis-empty text {
  display: block;
  font-size: 14px;
}
.diagnosis-empty text:last-child {
  font-size: 12px;
  color: var(--muted);
  margin-top: 5px;
}
.diagnosis-empty button {
  min-width: 44px;
  min-height: 44px;
  color: var(--navigation-ink);
  font-size: 14px;
}
.photo-tip {
  display: block;
  text-align: center;
  font-size: 12px;
  color: var(--muted);
  margin: 20px 8px 0;
}
.recent-result {
  display: flex;
  align-items: center;
  gap: 12px;
  width: 100%;
  padding: 16px;
  text-align: left;
  background: var(--surface);
  border-radius: 12px;
  margin-top: 14px;
}
.recent-result > image {
  width: 46px;
  height: 46px;
  border-radius: 8px;
  flex-shrink: 0;
}
.recent-result > view {
  flex: 1;
  min-width: 0;
}
.recent-result text {
  display: block;
  font-size: 14px;
}
.recent-result text:last-child {
  font-size: 12px;
  color: var(--muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.paused-upload {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px 14px;
  padding: 12px 14px;
  margin-top: 12px;
  border-radius: 12px;
  background: var(--warning-soft);
  font-size: 13px;
}

.diagnosis-visual {
  position: relative;
  width: 260px;
  height: 196px;
  margin: 8px auto;
}
.diagnosis-plant {
  position: absolute;
  left: 0;
  top: 0;
  width: 178px;
  height: 190px;
  border-radius: 14px;
}
.diagnosis-leaf {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 12px;
  background: var(--elevated);
  color: var(--muted);
  position: absolute;
  right: 0;
  bottom: 4px;
  width: 116px;
  height: 116px;
  border: 5px solid var(--surface);
  border-radius: 50%;
}
.magnify-connector {
  position: absolute;
  left: 126px;
  top: 99px;
  width: 54px;
  height: 2px;
  background: white;
  transform: rotate(28deg);
  transform-origin: left;
}
.capture-primary {
  flex: 1;
  min-height: 48px;
  border-radius: 24px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}
.capture-actions {
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 20px;
}
.album-button {
  flex: 1;
  min-height: 48px;
}
.diagnosis-main {
  min-width: 0;
}
.diagnosis-reference {
  min-width: 0;
}
.photo-panel {
  box-shadow: none;
}
@media (min-width: 1100px) {
  .diagnosis-layout {
    display: grid;
    grid-template-columns: minmax(340px, 1.1fr) minmax(280px, 1fr);
    gap: clamp(24px, 3vw, 48px);
    align-items: start;
  }
  .diagnosis-reference .crop-atlas {
    margin-top: 0;
  }
  .diagnosis-visual {
    width: 320px;
    height: 240px;
    margin: 18px auto;
  }
  .diagnosis-plant {
    width: 230px;
    height: 236px;
  }
  .diagnosis-leaf {
    width: 142px;
    height: 142px;
  }
  .camera-stage {
    padding: 4px 24px 24px;
  }
  .photo-panel {
    background: var(--surface);
  }
}

.camera-visual-caption {
  display: block;
  font-size: 11px;
  color: var(--muted);
  margin-top: 6px;
}
.guide-steps image {
  object-fit: cover;
}
</style>
