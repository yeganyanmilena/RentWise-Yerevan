# RentWise Yerevan — Accessibility Assessment

## Objective

RentWise Yerevan aims to provide an accessible and
user-friendly interface following ADA accessibility
principles and relevant WCAG guidelines.

## Assessment Methods

- Google Lighthouse accessibility audit.
- Manual keyboard navigation testing.
- Visual contrast inspection.
- Heading hierarchy validation.
- Form accessibility inspection.

## Accessibility Checklist

- [x] Descriptive page titles.
- [x] Logical heading hierarchy.
- [x] Descriptive form labels.
- [x] Keyboard navigation.
- [x] Visible keyboard focus.
- [x] Clear validation messages.
- [x] Improved text contrast.
- [x] Descriptive chart titles.
- [x] Textual presentation of prediction results.
- [ ] Complete ARIA attribute validation.
- [ ] Accessible names for all framework controls.
- [ ] Comprehensive screen reader testing.

## Accessibility Improvements

The initial Lighthouse accessibility score was 81/100.

The following improvements were implemented:

1. Improved sidebar text contrast.
2. Corrected the heading hierarchy.
3. Improved the semantic organization of page content.

The final Lighthouse accessibility score was 88/100.

## Manual Testing

Keyboard navigation was tested using Tab, Shift+Tab,
Enter, and other standard keyboard controls.

## Remaining Limitations

Some accessibility issues remain in Streamlit-generated
interface components, including ARIA attributes and
accessible names for certain controls.

The application has not been certified as fully
ADA or WCAG compliant.

## Future Improvements

- Conduct comprehensive screen reader testing.
- Resolve remaining ARIA-related issues.
- Improve accessibility of framework-generated controls.
- Conduct additional testing with users with disabilities.