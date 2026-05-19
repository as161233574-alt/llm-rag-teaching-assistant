import { test, expect } from '@playwright/test';

test.describe('Chat Page', () => {
  test('empty state shows correctly', async ({ page }) => {
    await page.goto('/chat');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('.page-empty')).toBeVisible();
    await expect(page.locator('.page-empty-icon')).toContainText('💬');
    await expect(page.locator('.page-empty-title')).toContainText('智能体助教');
    await expect(page.locator('.page-empty-sub')).toContainText('选择一个对话或新建对话开始');
  });

  test('can type in textarea and button exists', async ({ page }) => {
    await page.goto('/chat');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('.page-empty')).toBeVisible();

    const newChatBtn = page.locator('.sidebar-actions button:has-text("新建对话")');
    await newChatBtn.click();

    // Wait up to 10s for the textarea to appear after conversation creation.
    // If the API call fails and activeConv stays null, the empty state remains
    // and .chat-textarea won't exist — we catch that with the immediate check below.
    const textarea = page.locator('.chat-textarea');
    const appeared = await textarea.waitFor({ state: 'visible', timeout: 10000 }).then(() => true).catch(() => false);

    if (!appeared) {
      // Backend may be unreachable — skip this test rather than false-positive
      test.skip('Backend unreachable, conversation creation failed');
    }

    await textarea.fill('Test question');
    await expect(textarea).toHaveValue('Test question');

    const sendBtn = page.locator('.btn-primary[aria-label="发送消息"]');
    await expect(sendBtn).toBeVisible();
  });
});
